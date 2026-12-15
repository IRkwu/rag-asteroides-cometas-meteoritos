const form = document.querySelector("#formulario");
const question = document.querySelector("#pregunta");
const button = document.querySelector("#enviar");
const progress = document.querySelector("#progreso");
const errorMessage = document.querySelector("#error");
const status = document.querySelector("#estado");
const result = document.querySelector("#resultado");
const answerTitle = document.querySelector("#titulo-respuesta");
const answer = document.querySelector("#respuesta");
const fragments = document.querySelector("#fragmentos");
const emptySources = document.querySelector("#sin-fuentes");

async function request(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("No se pudo conectar con la API.");
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const message = response.status === 422
      ? "Escribe una pregunta de entre 1 y 1000 caracteres."
      : data?.detail?.mensaje || "No se pudo completar la solicitud.";
    const error = new Error(message);
    error.status = response.status;
    throw error;
  }
  if (!data) throw new Error("La API devolvió una respuesta inválida.");
  return data;
}

function appendText(parent, tag, value) {
  const element = document.createElement(tag);
  element.textContent = value;
  parent.append(element);
  return element;
}

function showSources(data) {
  const cited = new Set(data.fuentes.map(source => source.id));
  fragments.replaceChildren();
  for (const fragment of data.recuperados) {
    const row = document.createElement("li");
    const detail = document.createElement("details");
    const isCited = cited.has(fragment.id);
    detail.open = isCited;
    appendText(detail, "summary", [fragment.id, fragment.titulo, ...(isCited ? ["citada"] : [])].join(" · "));
    const origin = appendText(detail, "p", [fragment.institucion, fragment.seccion].join(" · "));
    origin.className = "origen";
    appendText(detail, "p", fragment.texto);
    if (/^https?:\/\//i.test(fragment.url)) {
      const link = appendText(detail, "a", "Abrir fuente original de " + fragment.id);
      link.href = fragment.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
    }
    row.append(detail);
    fragments.append(row);
  }
  fragments.hidden = data.recuperados.length === 0;
  emptySources.hidden = !fragments.hidden;
}

async function refreshStatus() {
  try {
    const data = await request("/estado");
    status.textContent = "Disponible · " + data.fragmentos + " fragmentos";
    status.dataset.estado = "listo";
  } catch (error) {
    status.textContent = error.message;
    status.dataset.estado = "error";
  }
}

question.addEventListener("input", () => {
  question.removeAttribute("aria-invalid");
  errorMessage.textContent = "";
});

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (button.getAttribute("aria-disabled") === "true") return;
  const value = question.value.trim();
  errorMessage.textContent = "";
  question.removeAttribute("aria-invalid");
  if (!value) {
    errorMessage.textContent = "Escribe una pregunta.";
    question.setAttribute("aria-invalid", "true");
    question.focus();
    return;
  }

  button.setAttribute("aria-disabled", "true");
  progress.textContent = "Buscando fragmentos y generando una respuesta…";
  result.hidden = true;
  fragments.hidden = true;
  emptySources.hidden = false;
  try {
    const data = await request("/consulta", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({pregunta: value}),
    });
    showSources(data);
    answer.textContent = data.respuesta;
    result.hidden = false;
    if (form.contains(document.activeElement)) answerTitle.focus();
  } catch (error) {
    errorMessage.textContent = error.message;
    if (error.status === 422) {
      question.setAttribute("aria-invalid", "true");
      question.focus();
    }
  } finally {
    button.removeAttribute("aria-disabled");
    progress.textContent = "";
    refreshStatus();
  }
});

refreshStatus();
