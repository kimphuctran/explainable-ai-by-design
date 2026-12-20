import { MODEL, DEFAULT_INPUTS, DEFAULT_TOLERANCES, PRESETS, evaluate, summarizeTerms } from "./model.js";

const state = {
  ...DEFAULT_INPUTS,
  tolerances: { ...DEFAULT_TOLERANCES },
  visibleCount: 2,
  preset: "measured"
};
const element = (id) => document.getElementById(id);
const featureNames = ["temperature", "vibration", "load"];
const fixed = (number, digits = 4) => (Math.abs(number) < 0.5 * 10 ** -digits ? 0 : number)
  .toFixed(digits).replace("-", "−");
const percent = (number) => (100 * number).toFixed(2) + "%";

function clearError() {
  element("input-error").hidden = true;
  document.querySelectorAll('[aria-invalid="true"]').forEach((input) => input.removeAttribute("aria-invalid"));
}

function inputError(input, message) {
  input.setAttribute("aria-invalid", "true");
  element("input-error").textContent = message + " The displayed result still uses the last valid record.";
  element("input-error").hidden = false;
}

function contributionRow(label, value, scale, className = "") {
  const row = document.createElement("tr");
  row.className = className;
  const name = document.createElement("td");
  name.textContent = label;
  const plotCell = document.createElement("td");
  const track = document.createElement("div");
  track.className = "bar-track";
  track.setAttribute("aria-hidden", "true");
  const bar = document.createElement("span");
  bar.className = value < 0 ? "bar negative" : "bar";
  const width = Math.abs(value) / scale * 50;
  bar.style.width = width + "%";
  bar.style.left = (value < 0 ? 50 - width : 50) + "%";
  track.append(bar);
  plotCell.append(track);
  const amount = document.createElement("td");
  amount.className = "term-value";
  amount.textContent = fixed(value);
  row.append(name, plotCell, amount);
  return row;
}

function render() {
  const record = evaluate({
    temperature: state.temperature,
    vibration: state.vibrationMissing ? null : state.vibration,
    load: state.load,
    vibrationMissing: state.vibrationMissing
  }, state.tolerances);
  const display = summarizeTerms(record, state.visibleCount);
  featureNames.forEach((name) => {
    element(name + "-range").value = state[name];
    element(name + "-value").value = state[name];
    element(name + "-range").setAttribute("aria-valuetext", state[name] + " " + MODEL.features[name].unit);
    element(name + "-tolerance").value = state.tolerances[name];
  });
  element("vibration-missing").checked = state.vibrationMissing;
  ["vibration-range", "vibration-value", "vibration-tolerance"].forEach((id) => {
    element(id).disabled = state.vibrationMissing;
  });
  element("display-limit").value = state.visibleCount;
  document.querySelectorAll("[data-preset]").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.preset === state.preset));
  });
  element("missingness-explanation").textContent = state.vibrationMissing
    ? "The model uses its 2 mm/s reference, making the vibration value term zero, and adds the specified missingness term +0.45."
    : "An observed vibration enters the value component. The missingness term is zero.";

  element("score").textContent = fixed(record.score);
  element("probability").textContent = percent(record.probability);
  element("bound").textContent = "±" + fixed(record.certificate.bound);
  element("live-summary").textContent = "Score " + fixed(record.score) + ", logistic output "
    + percent(record.probability) + ", measurement bound plus or minus " + fixed(record.certificate.bound) + ".";

  const scale = Math.max(1, Math.abs(record.intercept), Math.abs(display.remainder),
    ...display.visible.map((term) => Math.abs(term.value)));
  const rows = element("component-rows");
  rows.replaceChildren(contributionRow("Intercept", record.intercept, scale, "baseline-row"));
  display.visible.forEach((term) => rows.append(contributionRow(term.label, term.value, scale)));
  rows.append(contributionRow("Signed remainder", display.remainder, scale, "remainder-row"));
  let equation = fixed(record.intercept);
  [...display.visible.map((term) => term.value), display.remainder].forEach((value) => {
    equation += (value < 0 ? " − " : " + ") + fixed(Math.abs(value));
  });
  element("reconstruction-equation").textContent = equation + " = " + fixed(record.score);
  element("remainder-description").textContent = display.omitted.length
    ? "Remainder = the signed sum of " + display.omitted.map((term) => term.label.toLowerCase()).join(" and ") + "."
    : "Every native term is displayed; the remainder is zero.";
  element("reconstruction-residual").textContent = "Reconstruction residual: "
    + (Math.abs(display.residual) < 1e-12 ? "< 10⁻¹²" : Math.abs(display.residual).toExponential(2))
    + " score units · shown values rounded.";
  const termList = element("all-term-list");
  termList.replaceChildren();
  record.terms.forEach((term) => {
    const name = document.createElement("dt");
    name.textContent = term.label + " · " + term.detail;
    const value = document.createElement("dd");
    value.textContent = fixed(term.value);
    termList.append(name, value);
  });

  element("bound-equation").textContent = "B = " + record.certificate.terms.map((term) => fixed(term.value)).join(" + ")
    + " = " + fixed(record.certificate.bound) + " score units.";
  element("probability-interval").textContent = percent(record.certificate.lowerProbability)
    + " – " + percent(record.certificate.upperProbability);
  element("interval-band").style.left = (record.certificate.lowerProbability * 100) + "%";
  element("interval-band").style.width = ((record.certificate.upperProbability - record.certificate.lowerProbability) * 100) + "%";
  element("interval-point").style.left = (record.probability * 100) + "%";
  element("bound-assumption").textContent = state.vibrationMissing
    ? "The bound covers recorded temperature and load within their domains. The missingness flag and imputed vibration remain fixed; the unknown vibration value is not bounded."
    : "The bound covers measurement changes within the stated domains at fixed missingness. pp means percentage points.";
}

featureNames.forEach((name) => {
  const specification = MODEL.features[name];
  element(name + "-range").addEventListener("input", (event) => {
    clearError();
    state[name] = event.target.valueAsNumber;
    state.preset = null;
    render();
  });
  element(name + "-value").addEventListener("change", (event) => {
    const value = event.target.valueAsNumber;
    if (!Number.isFinite(value) || value < specification.min || value > specification.max) {
      inputError(event.target, "Enter " + specification.label.toLowerCase() + " between "
        + specification.min + " and " + specification.max + " " + specification.unit + ".");
      return;
    }
    clearError();
    state[name] = value;
    state.preset = null;
    render();
  });
  element(name + "-tolerance").addEventListener("change", (event) => {
    const value = event.target.valueAsNumber;
    const maximum = Number(event.target.max);
    if (!Number.isFinite(value) || value < 0 || value > maximum) {
      inputError(event.target, "Enter a " + specification.label.toLowerCase() + " tolerance between 0 and " + maximum + ".");
      return;
    }
    clearError();
    state.tolerances[name] = value;
    render();
  });
});

element("vibration-missing").addEventListener("change", (event) => {
  clearError();
  state.vibrationMissing = event.target.checked;
  state.preset = null;
  render();
});
element("display-limit").addEventListener("change", (event) => {
  clearError();
  state.visibleCount = Number(event.target.value);
  render();
});
document.querySelectorAll("[data-preset]").forEach((button) => {
  button.addEventListener("click", () => {
    clearError();
    Object.assign(state, PRESETS[button.dataset.preset]);
    state.preset = button.dataset.preset;
    render();
  });
});
element("reset").addEventListener("click", () => {
  clearError();
  Object.assign(state, DEFAULT_INPUTS);
  state.tolerances = { ...DEFAULT_TOLERANCES };
  state.visibleCount = 2;
  state.preset = "measured";
  render();
});
render();
