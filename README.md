# RAG de asteroides, cometas y meteoritos

## Proyecto del Electivo Profesional de Deep Learning

Asistente que responde preguntas sobre cuerpos menores del sistema solar con evidencia de un corpus de la NASA en español. Cita el fragmento del que obtuvo cada dato y se abstiene cuando el corpus no lo contiene. Todo corre en local con Ollama.

El desarrollo completo, los experimentos y sus resultados están en [`Proyecto.ipynb`](Proyecto.ipynb). El [informe en PDF](informe-deep-learning.pdf) se compila desde [`informe/`](informe/AvanceFinal.tex).

## Estructura

| Carpeta | Contenido |
| --- | --- |
| `app/` | `rag.py` (indexación, recuperación y generación), `main.py` (API FastAPI) y `web/` (interfaz de consulta). |
| `datos/` | Corpus, preguntas y referencias de desarrollo y de la prueba reservada, e índice local (`datos/indice.json`). |
| `resultados/` | Comparación de los tres LLM con su evaluación, matriz de decisión, recuperación en desarrollo, prueba reservada y verificación de calidad. |
| `informe/` | Fuente LaTeX del informe. |

## Datos

- [Corpus](datos/corpus.json) con 26 fragmentos de diez páginas de NASA Ciencia y NASA Space Place.
- [Preguntas de desarrollo](datos/preguntas-desarrollo.csv) y [sus referencias](datos/referencias-desarrollo.csv).
- [Preguntas reservadas](datos/preguntas-reservadas.csv) y [sus referencias](datos/referencias-reservadas.csv) para la evaluación final.

## Resultados

- [Comparación de modelos](resultados/resultados-comparacion.csv): 120 respuestas con su evaluación, F1, tiempos, tokens y VRAM.
- [Matriz de decisión](resultados/matriz-decision-rag.csv). Se eligió Gemma 3 4B como generador.
- [Recuperación en desarrollo](resultados/recuperacion-desarrollo.csv) con k=3 y k=5, y [prueba reservada](resultados/evaluacion-reservada.csv) sin documentos y con RAG.
- [Verificación de calidad](resultados/verificacion-calidad.json), generada por el notebook.

## Notebook

Se necesita Python 3.10 o superior y Ollama con `gemma3:4b` y `qwen3-embedding:0.6b`. Para reejecutar la comparación de modelos también se necesitan `llama3.2:3b` y `qwen3.5:4b`.

```powershell
python -m pip install -r requirements.txt
python .\app\rag.py indexar
```

Abre `Proyecto.ipynb` desde la raíz del repositorio y ejecuta todas las celdas. Por defecto, la comparación de modelos y la evaluación de recuperación se leen desde `resultados/`. Cambia `REEJECUTAR = True` en la primera celda de código para volver a ejecutarlas contra Ollama; esto sobrescribe esos archivos. La consulta de demostración, la API y las pruebas de calidad se ejecutan siempre en vivo.

## Consultar con el RAG

Con Ollama abierto, ejecuta desde la raíz del repositorio.

```powershell
python .\app\rag.py indexar
python .\app\rag.py consultar '¿Cuántos gramos pesaba la muestra de Bennu estudiada por el equipo de OSIRIS-REx?'
```

La consulta devuelve la respuesta, los fragmentos recuperados y las fuentes citadas. Se recuperan tres fragmentos por defecto. Usa `--k` para cambiar esa cantidad. Vuelve a ejecutar `indexar` si cambia el corpus o el modelo de embeddings.

El índice `datos/indice.json` guarda un vector por fragmento, sus metadatos y la huella del corpus. Al reconstruirlo se conservan los identificadores que usan las referencias.

## Interfaz y API

Con Ollama abierto y el índice construido, ejecuta desde la raíz del repositorio.

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Abre [la interfaz local](http://127.0.0.1:8000/) o la [documentación interactiva](http://127.0.0.1:8000/docs).

| Método y ruta | Uso |
| --- | --- |
| `GET /estado` | Comprueba el índice, los modelos y la conexión con Ollama. |
| `POST /consulta` | Recibe `{"pregunta": "¿Cuánto pesó la muestra de Bennu?"}` y retorna la respuesta, los fragmentos recuperados y las fuentes citadas. |

La API devuelve 422 para preguntas inválidas, 503 si falta el índice o el servicio no está disponible, y 502 si Ollama devuelve un error o la respuesta no tiene citas válidas. Una abstención es una respuesta válida con estado `abstencion`.

## Reproducir con Docker Compose

Con Docker Desktop o Docker Engine y Compose disponibles, ejecuta desde la raíz del repositorio. La primera ejecución descarga las imágenes base y los dos modelos.

```powershell
docker compose up -d --wait ollama
docker compose exec ollama ollama pull qwen3-embedding:0.6b
docker compose exec ollama ollama pull gemma3:4b
docker compose build api
docker compose run --rm api python app/rag.py indexar
docker compose up -d --wait api
```

Abre [la interfaz en Docker](http://127.0.0.1:8001/) o [su documentación interactiva](http://127.0.0.1:8001/docs). El puerto de la API se publica en `127.0.0.1:8001`. Cambia la variable `RAG_PORT` si ese puerto ya está ocupado. Ollama solo escucha dentro de Compose en `http://ollama:11434`, configurada en la API mediante `RAG_OLLAMA_URL`.

Los modelos quedan en el volumen `modelos`. La carpeta `datos/` se monta desde el equipo, así que el índice se guarda en `datos/indice.json` y se conserva al detener el entorno. Si editas el corpus o actualizas el modelo de embeddings, vuelve a ejecutar el comando `indexar` y reinicia la API con `docker compose restart api`.

Para detener el entorno conservando los modelos y el índice, usa `docker compose down`. La configuración base usa CPU, por lo que puede ser más lenta que Ollama local con GPU.

## Limitaciones

- El corpus cubre diez páginas de NASA y un solo dominio.
- La verificación automática comprueba la procedencia de las citas; la corrección de la respuesta se evalúa por separado.
- La API es para uso local y no tiene autenticación.
