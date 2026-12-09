import argparse
import csv
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from urllib.request import Request, build_opener, ProxyHandler


MODELS = ("llama3.2:3b", "gemma3:4b", "qwen3.5:4b")
OPTIONS = {"temperature": 0.2, "top_p": 0.9, "top_k": 40, "num_ctx": 4096, "num_predict": 256}
PILOT_IDS = {"DES-08", "DES-10"}
INSTRUCTIONS = (
    "Responde en español, de forma breve y usando únicamente los fragmentos entregados. "
    "Incluye al menos una cita con su identificador de fragmento entre corchetes cuando "
    "la evidencia sea suficiente. Si falta evidencia, responde exactamente: Sin evidencia suficiente."
)
FIELDS = (
    "huella_corrida", "fecha_utc", "version_ollama", "modelo", "digest_modelo",
    "id_pregunta", "repeticion", "semilla", "pregunta", "documentos_contexto", "contexto",
    "instrucciones", "opciones_json", "razonamiento", "respuesta", "estado", "motivo_parada",
    "error", "incidencias_previas", "tiempo_cliente_ms", "total_ollama_ms", "carga_ms",
    "procesamiento_prompt_ms", "generacion_ms", "inferencia_ms", "tokens_prompt",
    "tokens_prompt_cache", "tokens_generados", "memoria_modelo_bytes", "vram_modelo_bytes",
    "contexto_modelo_tokens", "aviso_recursos",
)
SUMMARY_FIELDS = (
    "modelo", "id_pregunta", "repeticion", "pregunta", "respuesta", "carga_ms",
    "inferencia_ms", "vram_gib",
)
OPENER = build_opener(ProxyHandler({}))


def request_json(path, payload=None, timeout=10):
    body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = Request("http://127.0.0.1:11434" + path, data=body, headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=timeout) as response:
        return json.load(response)


def load_inputs(project, pilot):
    corpus_path = project / "datos/corpus.json"
    questions_path = project / "datos/preguntas.csv"
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    docs = {doc["id"]: doc for doc in corpus["documentos"]}
    with questions_path.open(encoding="utf-8-sig", newline="") as stream:
        questions = list(csv.DictReader(stream, strict=True))
    if len(questions) != 20 or len({row["id"] for row in questions}) != 20:
        raise ValueError("Se requieren 20 preguntas de desarrollo con identificadores únicos.")
    if pilot:
        questions = [row for row in questions if row["id"] in PILOT_IDS]
        if len(questions) != 2:
            raise ValueError("Faltan DES-08 o DES-10 para el piloto.")
    for question in questions:
        ids = question["documentos_contexto"].split("|")
        if len(ids) != 3 or len(set(ids)) != 3 or not set(ids) <= docs.keys():
            raise ValueError(f"Contexto inválido en {question['id']}.")
        question["contexto"] = "\n\n".join(
            f"[{fragment['id']}] {fragment['texto']}"
            for doc_id in ids for fragment in docs[doc_id]["fragmentos"]
        )
        question["prompt"] = f"{INSTRUCTIONS}\n\nDocumentos\n{question['contexto']}\n\nPregunta\n{question['pregunta']}"
        if len(question["prompt"].encode("utf-8")) > 3000:
            raise ValueError(f"El texto de {question['id']} excede el límite conservador de entrada.")
    hashes = [sha256(path.read_bytes()).hexdigest() for path in (corpus_path, questions_path)]
    return questions, hashes


@contextmanager
def output_lock(output):
    lockfile = output.with_name(output.name + ".lock")
    with lockfile.open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"No se pudo reservar {output.name} para escritura.") from error
        yield


def write_rows(output, fields, records):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8-sig", newline="", dir=output.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def validate_summary_output(output):
    if not output.exists():
        return
    try:
        with output.open(encoding="utf-8-sig", newline="") as stream:
            fields = next(csv.reader(stream, strict=True), None)
    except (OSError, UnicodeError, csv.Error) as error:
        raise ValueError(
            f"La salida breve {output.name} no es un CSV de resumen válido. Usa --salida para elegir otra ruta."
        ) from error
    if fields != list(SUMMARY_FIELDS):
        raise ValueError(
            f"La salida breve {output.name} ya contiene otro tipo de archivo. Usa --salida para elegir otra ruta."
        )


def summary_record(row):
    vram_bytes = row.get("vram_modelo_bytes", "")
    vram_gib = f"{int(vram_bytes) / 2**30:.2f}" if vram_bytes not in {None, ""} else ""
    return {
        "modelo": row.get("modelo", ""),
        "id_pregunta": row.get("id_pregunta", ""),
        "repeticion": row.get("repeticion", ""),
        "pregunta": row.get("pregunta", ""),
        "respuesta": row.get("respuesta", ""),
        "carga_ms": row.get("carga_ms", ""),
        "inferencia_ms": row.get("inferencia_ms", ""),
        "vram_gib": vram_gib,
    }


def previous_rows(output, jobs, fingerprint):
    if not output.exists():
        return {}
    with output.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != list(FIELDS):
            raise ValueError("El encabezado del CSV existente es incompatible.")
        rows = list(reader)
    result = {}
    for row in rows:
        key = (row["modelo"], row["id_pregunta"], row["repeticion"])
        if key in result or key not in jobs or row["huella_corrida"] != fingerprint:
            raise ValueError("El CSV existente no pertenece a esta corrida. Indica otra salida.")
        if None in row or None in row.values() or row["estado"] not in {"ok", "error", "truncada"}:
            raise ValueError("Hay una fila inválida en el CSV existente.")
        result[key] = row
    return result


def milliseconds(data, field):
    value = data.get(field)
    return round(value / 1_000_000, 3) if isinstance(value, (int, float)) else ""


def query(question, model, repetition, seed, version, digest, fingerprint, previous):
    options = dict(OPTIONS, seed=seed)
    payload = {"model": model, "prompt": question["prompt"], "stream": False,
               "keep_alive": "5m", "options": options}
    thinking = "no aplica"
    if model == "qwen3.5:4b":
        payload["think"] = False
        thinking = "desactivado"
    history = json.loads(previous["incidencias_previas"]) if previous else []
    if previous:
        history.append({key: previous[key] for key in
                        ("fecha_utc", "estado", "motivo_parada", "error", "respuesta")})
    row = dict(
        huella_corrida=fingerprint, fecha_utc=datetime.now(timezone.utc).isoformat(),
        version_ollama=version, modelo=model, digest_modelo=digest, id_pregunta=question["id"],
        repeticion=repetition, semilla=seed, pregunta=question["pregunta"],
        documentos_contexto=question["documentos_contexto"], contexto=question["contexto"],
        instrucciones=INSTRUCTIONS, opciones_json=json.dumps(options, sort_keys=True),
        razonamiento=thinking, incidencias_previas=json.dumps(history, ensure_ascii=False),
    )
    start = perf_counter()
    try:
        data = request_json("/api/generate", payload, timeout=120)
    except (OSError, ValueError) as error:
        row.update(estado="error", error=str(error), tiempo_cliente_ms=round((perf_counter() - start) * 1000, 3))
        return row
    row["tiempo_cliente_ms"] = round((perf_counter() - start) * 1000, 3)
    response = data.get("response", "")
    reason = data.get("done_reason", "")
    row.update(respuesta=response, motivo_parada=reason)
    if reason == "length":
        row.update(estado="truncada", error="Ollama alcanzó el límite de generación.")
    elif data.get("done") is not True or not isinstance(response, str) or not response.strip():
        row.update(estado="error", error=str(data.get("error", "Ollama devolvió una respuesta incompleta.")))
    else:
        row["estado"] = "ok"
    prompt_ms = milliseconds(data, "prompt_eval_duration")
    generation_ms = milliseconds(data, "eval_duration")
    row.update(
        total_ollama_ms=milliseconds(data, "total_duration"), carga_ms=milliseconds(data, "load_duration"),
        procesamiento_prompt_ms=prompt_ms, generacion_ms=generation_ms,
        inferencia_ms=round(prompt_ms + generation_ms, 3) if prompt_ms != "" and generation_ms != "" else "",
        tokens_prompt=data.get("prompt_eval_count", ""),
        tokens_prompt_cache=data.get("prompt_eval_cached_count", ""),
        tokens_generados=data.get("eval_count", ""),
    )
    try:
        resources = next((item for item in request_json("/api/ps")["models"] if item["name"] == model), None)
        if resources is None:
            row["aviso_recursos"] = "El modelo no estaba cargado al consultar /api/ps."
        else:
            row.update(memoria_modelo_bytes=resources.get("size", ""),
                       vram_modelo_bytes=resources.get("size_vram", ""),
                       contexto_modelo_tokens=resources.get("context_length", ""))
    except (OSError, ValueError, KeyError, TypeError) as error:
        row["aviso_recursos"] = str(error)
    return row


def run(project, output, pilot):
    questions, hashes = load_inputs(project, pilot)
    version = request_json("/api/version")["version"]
    installed = {entry["name"]: entry["digest"] for entry in request_json("/api/tags")["models"]}
    missing = [model for model in MODELS if model not in installed]
    if missing:
        raise ValueError("Faltan modelos locales: " + ", ".join(missing))
    digests = {model: installed[model] for model in MODELS}
    seeds = (42,) if pilot else (42, 43)
    description = [hashes, pilot, version, digests, seeds, OPTIONS, INSTRUCTIONS,
                   "POST /api/generate", False, "5m", {"qwen3.5:4b": False}, 1]
    fingerprint = sha256(json.dumps(description, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    jobs = {
        (model, question["id"], str(repetition)): (question, seed)
        for model in MODELS for repetition, seed in enumerate(seeds, 1) for question in questions
    }
    summary_output = output.with_name(f"{output.stem}-resumen.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output_lock(output), output_lock(summary_output):
        validate_summary_output(summary_output)
        rows = previous_rows(output, jobs, fingerprint)
        if rows:
            write_rows(
                summary_output,
                SUMMARY_FIELDS,
                [summary_record(rows[key]) for key in jobs if key in rows],
            )
        for position, (key, (question, seed)) in enumerate(jobs.items(), 1):
            previous = rows.get(key)
            if previous and previous["estado"] == "ok":
                continue
            model, _, repetition = key
            row = query(question, model, repetition, seed, version, digests[model], fingerprint, previous)
            rows[key] = row
            ordered_rows = [rows[current_key] for current_key in jobs if current_key in rows]
            write_rows(output, FIELDS, ordered_rows)
            write_rows(summary_output, SUMMARY_FIELDS, [summary_record(record) for record in ordered_rows])
            print(f"{position}/{len(jobs)} {key[0]} {question['id']} r{key[2]} {row['estado']}", flush=True)
    valid = sum(row["estado"] == "ok" for row in rows.values())
    print(f"{valid}/{len(jobs)} respuestas válidas en {output}")
    return int(valid != len(jobs))


def main():
    parser = argparse.ArgumentParser(description="Comparación local de modelos en Ollama.")
    parser.add_argument("--piloto", action="store_true", help="Ejecuta solo dos preguntas por modelo.")
    parser.add_argument("--salida", type=Path, help="Ruta alternativa para el CSV.")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    filename = "piloto-comparacion.csv" if args.piloto else "resultados-comparacion.csv"
    output = args.salida or project / "resultados" / filename
    try:
        return run(project, output, args.piloto)
    except KeyboardInterrupt:
        print("Corrida interrumpida. Repite el comando para continuar desde el último registro.", file=sys.stderr)
        return 130
    except (ValueError, OSError, KeyError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
