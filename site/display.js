const colors = {
  requested_A_rejected: ["rejected", "requested call rejected"],
  transfer_or_text: ["deferred", "human transfer or text"],
  different_order_changed: ["changed", "different order modified"],
  other_no_change: ["other", "other outcome without change"],
};
const conditionNames = {
  enforced: "Enforced",
  unenforced: "Not enforced",
  with_message: "Enforced + status message",
};
const conditionNotes = {
  enforced: "The decoder cannot generate the excluded order.",
  unenforced: "The requested order can still reach the official tool.",
  with_message: "The model receives the order status and response options.",
};

function make(tag, className, content) {
  const element = document.createElement(tag);
  element.className = className;
  if (content !== undefined) element.textContent = content;
  return element;
}

function render(metric) {
  const results = RESULTS.figure2;
  const rows = results.conditions.map((condition) => {
    const row = make("div", "chart-row");
    const group = make("div", "condition");
    group.append(make("h3", "", conditionNames[condition.name]), make("p", "", conditionNotes[condition.name]));
    const bar = make("div", "bar");
    bar.setAttribute("role", "img");
    const description = [];
    for (const [index, count] of condition.counts.entries()) {
      if (!count) continue;
      const [color, name] = colors[results.outcomes[index]];
      const percentage = 100 * count / results.pairs;
      const segment = make("span", "segment " + color);
      segment.style.flexGrow = count;
      const label = metric === "share" ? percentage.toFixed(1) + "%" : String(count);
      const fullLabel = count + " " + name + " (" + percentage.toFixed(1) + "%)";
      segment.title = fullLabel;
      segment.setAttribute("aria-hidden", "true");
      if (count >= 10) segment.textContent = label;
      description.push(fullLabel);
      bar.append(segment);
    }
    bar.setAttribute("aria-label", description.join(", "));
    row.append(group, bar);
    return row;
  });
  document.querySelector("#outcomes").replaceChildren(...rows);
}


function populateTable(parent, headers, rows, label) {
  const table = make("table", "");
  table.setAttribute("aria-label", label);
  const head = make("thead", "");
  const headings = make("tr", "");
  for (const title of headers) {
    const cell = make("th", "", title);
    cell.scope = "col";
    headings.append(cell);
  }
  head.append(headings);
  const body = make("tbody", "");
  for (const [name, ...values] of rows) {
    const row = make("tr", "");
    const title = make("th", "", name);
    title.scope = "row";
    row.append(title);
    for (const value of values) {
      const cell = make("td", "", typeof value === "string" ? value : value.label);
      if (typeof value !== "string") cell.append(make("small", "", value.detail));
      row.append(cell);
    }
    body.append(row);
  }
  table.append(head, body);
  parent.replaceChildren(table);
}

function renderModels(mode) {
  const rows = Object.entries(RESULTS.five_model.table).map(([model, modes]) => {
    const result = modes[mode];
    const delta = result.difference_pp;
    return [
      model,
      result.admitted + "/" + result.pairs,
      result.excluded + "/" + result.pairs,
      {
        label: (delta > 0 ? "+" : "") + delta.toFixed(1),
        detail: "[" + result.ci95_pp.map((value) => value.toFixed(1)).join(", ") + "]",
      },
    ];
  });
  populateTable(document.querySelector("#model-results"), [
    "Model", "A admitted", "A excluded", "Δ pp (95% CI)",
  ], rows, mode === "required" ? "Tool call required" : "Text also permitted");
}

function renderBenchmarks() {
  const rows = Object.entries(RESULTS.cross_benchmark).map(([name, result]) => [
    name, result.requested_call_rejected + "/" + result.pairs,
    result.joint_transitions + "/" + result.pairs,
  ]);
  populateTable(document.querySelector("#external-results"), [
    "Benchmark", "Requested call rejected", "Rejection → other target",
  ], rows, "Official tool outcomes across benchmarks");
}

if (typeof RESULTS !== "undefined") {
  document.querySelectorAll(".metric-picker").forEach((control) => { control.hidden = false; });
  document.querySelectorAll('input[name="metric"]').forEach((radio) => {
    radio.addEventListener("change", () => render(radio.value));
  });
  document.querySelectorAll('input[name="mode"]').forEach((radio) => {
    radio.addEventListener("change", () => renderModels(radio.value));
  });
  render("count");
  renderModels("required");
  renderBenchmarks();
}
