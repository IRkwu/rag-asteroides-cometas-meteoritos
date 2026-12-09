# RAG de asteroides, cometas y meteoritos

Proyecto del Electivo Profesional de Deep Learning de la Universidad de Los Lagos, realizado por Álvaro Andler y Elías Soto. Se compararon tres modelos locales con Ollama para elegir el generador de un asistente que responde con evidencia documental sobre cuerpos menores del sistema solar.

[Informe del Avance 1 (PDF)](informe-deep-learning.pdf)

## Datos

- [Corpus](datos/corpus.json) con 26 fragmentos de diez páginas de NASA Ciencia y NASA Space Place.
- [Preguntas de desarrollo](datos/preguntas.csv) y [guía de corrección](datos/guia-de-correccion.csv).
- [Preguntas reservadas](datos/prueba-reservada.json) y [sus referencias](datos/referencias-reservadas.json) para la evaluación final.

## Resultados

- [Resumen de la comparación](resultados/resultados-comparacion-resumen.csv) y [registro completo](resultados/resultados-comparacion.csv) de las 120 consultas.
- [Evaluación por respuesta](resultados/evaluacion-respuestas.csv) y [matriz de decisión](resultados/matriz-decision-rag.csv). Se eligió Gemma 3 4B como generador para la siguiente etapa.

## Reproducir la comparación

Se necesita Python 3.10 o superior y Ollama con los modelos `llama3.2:3b`, `gemma3:4b` y `qwen3.5:4b` instalados. Con Ollama abierto, ejecutar desde la raíz del repositorio.

```powershell
python .\experimentos\comparar-modelos.py --piloto
python .\experimentos\comparar-modelos.py
```

El script actualiza los dos CSV en `resultados/` después de cada consulta y conserva las respuestas válidas al reanudar. Si cambian los datos, la configuración, la versión de Ollama o la de los modelos, usa `--salida` con otro archivo para iniciar una corrida. Agrega `--piloto` para probar dos preguntas por modelo.

