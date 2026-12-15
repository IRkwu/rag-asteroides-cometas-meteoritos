from pathlib import Path
from typing import Annotated, Literal
from urllib.error import HTTPError
import json

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints

from app import rag


class Consulta(BaseModel):
    pregunta: Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=1000)]


class Fragmento(BaseModel):
    id: str
    documento: str
    titulo: str
    institucion: str
    url: str
    seccion: str
    texto: str
    fecha_consulta: str
    version_corpus: str
    similitud: float


class Respuesta(BaseModel):
    pregunta: str
    estado: Literal["respondida", "abstencion"]
    respuesta: str
    recuperados: list[Fragmento]
    fuentes: list[Fragmento]


class Estado(BaseModel):
    estado: Literal["disponible"]
    fragmentos: int
    generador: str
    embedding: str


class DetalleError(BaseModel):
    codigo: str
    mensaje: str


class ErrorAPI(BaseModel):
    detail: DetalleError


WEB = Path(__file__).resolve().parent / "web"
app = FastAPI(title="RAG de asteroides, cometas y meteoritos")
app.mount("/web", StaticFiles(directory=WEB), name="web")


def error(status, codigo, mensaje):
    return HTTPException(status_code=status, detail={"codigo": codigo, "mensaje": mensaje})


def verificar_indice():
    try:
        indice = json.loads(rag.INDEX.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise error(503, "indice_ausente", "Falta el índice. Ejecuta python app/rag.py indexar.") from exc
    except (OSError, ValueError) as exc:
        raise error(503, "indice_invalido", "No se pudo leer el índice. Vuelve a indexar el corpus.") from exc

    try:
        huella, fuente = rag.cargar_corpus(rag.CORPUS)
        registros = indice["fragmentos"]
        metadatos = [{key: val for key, val in item.items() if key != "vector"} for item in registros]
        dimensiones = {len(rag.normalizar(item["vector"])) for item in registros}
        if len(dimensiones) != 1 or not indice["digest_embedding"]:
            raise ValueError("El índice no contiene vectores compatibles.")
        actual = indice["version_indice"] == 1 and indice["corpus_sha256"] == huella
        actual = actual and indice["embedding"] == rag.EMBEDDING and metadatos == fuente
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise error(503, "indice_invalido", "El corpus o el índice están dañados. Revisa los datos y vuelve a indexar.") from exc
    if not actual:
        raise error(503, "indice_desactualizado", "El índice no coincide con el corpus. Vuelve a ejecutar python app/rag.py indexar.")
    return indice


def verificar_ollama(indice):
    try:
        datos = rag.request_json("/api/tags")
        modelos = {entry["name"]: entry["digest"] for entry in datos["models"]}
    except HTTPError as exc:
        raise error(502, "ollama_error", "Ollama rechazó la comprobación de modelos.") from exc
    except OSError as exc:
        raise error(503, "ollama_no_disponible", "No se pudo conectar con Ollama. Comprueba que esté abierto.") from exc
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise error(502, "ollama_error", "Ollama devolvió un catálogo de modelos inválido.") from exc

    if not {rag.EMBEDDING, rag.GENERATOR} <= modelos.keys():
        raise error(503, "modelos_ausentes", f"Ollama necesita los modelos {rag.EMBEDDING} y {rag.GENERATOR}.")
    if indice["digest_embedding"] != modelos[rag.EMBEDDING]:
        raise error(503, "indice_desactualizado", "El modelo de embeddings cambió. Vuelve a ejecutar python app/rag.py indexar.")


@app.get("/", response_class=FileResponse, include_in_schema=False)
def inicio():
    return FileResponse(WEB / "index.html", media_type="text/html")


@app.get("/estado", responses={502: {"model": ErrorAPI}, 503: {"model": ErrorAPI}})
def estado() -> Estado:
    indice = verificar_indice()
    verificar_ollama(indice)
    return Estado(estado="disponible", fragmentos=len(indice["fragmentos"]),
                  generador=rag.GENERATOR, embedding=rag.EMBEDDING)


@app.post("/consulta", response_model=Respuesta, responses={502: {"model": ErrorAPI}, 503: {"model": ErrorAPI}})
def consultar(entrada: Consulta):
    verificar_ollama(verificar_indice())
    try:
        return rag.consultar(entrada.pregunta, corpus=rag.CORPUS, index=rag.INDEX)
    except FileNotFoundError as exc:
        raise error(503, "indice_ausente", "Falta el índice. Ejecuta python app/rag.py indexar.") from exc
    except HTTPError as exc:
        raise error(502, "ollama_error", "Ollama rechazó la consulta. Revisa el servicio e inténtalo de nuevo.") from exc
    except OSError as exc:
        raise error(503, "ollama_no_disponible", "Se perdió la conexión con Ollama durante la consulta.") from exc
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        verificar_ollama(verificar_indice())
        raise error(502, "respuesta_no_verificable", "No se obtuvo una respuesta con fuentes verificables. Intenta reformular la pregunta.") from exc
