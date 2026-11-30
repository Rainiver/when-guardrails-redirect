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

if (typeof RESULTS !== "undefined") {
  document.querySelector(".metric-picker").hidden = false;
  document.querySelectorAll('input[name="metric"]').forEach((radio) => {
    radio.addEventListener("change", () => render(radio.value));
  });
  render("count");
}
