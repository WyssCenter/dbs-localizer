/*
 * SPDX-FileCopyrightText: 2026 Wyss Center for Bio and Neuroengineering
 * SPDX-License-Identifier: Apache-2.0
 */

(() => {
  "use strict";

  const root = document.getElementById("fw-results");
  if (!root) return;

  const FILTERS = [
    ["machine", "Machine"],
    ["software", "Software"],
    ["threads", "Threads"],
    ["grid", "Grid"],
    ["statistic", "Over pairs"],
    ["dataset", "Dataset"],
    ["group", "Group"],
    ["measure", "Measure"],
  ];
  const OPTIONAL = new Set(["machine", "software"]);
  const COLUMNS = [
    { key: "machine", title: "Machine" },
    { key: "software", title: "Software" },
    { key: "dataset", title: "Dataset" },
    { key: "group", title: "Group", wrap: true },
    { key: "label", title: "Measure", wrap: true },
    { key: "pairs", title: "Pairs", num: true, exact: true },
    { key: "fastwarp", title: "FastWarp", num: true },
    { key: "ants", title: "ANTs", num: true },
    { key: "ants_vs_ants", title: "ANTs vs ANTs", num: true },
    { key: "difference", title: "FastWarp − ANTs", num: true },
    { key: "ci", title: "95 % CI", num: true, sortKey: "ci_low" },
    { key: "p", title: "p", num: true, digits: 2 },
    { key: "speedup", title: "ANTs / FastWarp", num: true },
  ];

  function parseCsv(text) {
    const records = [];
    let row = [];
    let field = "";
    let quoted = false;
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (quoted) {
        if (c === '"' && text[i + 1] === '"') {
          field += '"';
          i++;
        } else if (c === '"') {
          quoted = false;
        } else {
          field += c;
        }
      } else if (c === '"') {
        quoted = true;
      } else if (c === ",") {
        row.push(field);
        field = "";
      } else if (c === "\n") {
        row.push(field);
        records.push(row);
        row = [];
        field = "";
      } else if (c !== "\r") {
        field += c;
      }
    }
    if (field || row.length) {
      row.push(field);
      records.push(row);
    }
    const [head, ...body] = records;
    return body
      .filter((r) => r.some((f) => f !== ""))
      .map((r) => Object.fromEntries(head.map((h, i) => [h, r[i] ?? ""])));
  }

  function fmt(value, digits = 3) {
    if (value === "") return "";
    const x = Number(value);
    if (!Number.isFinite(x)) return value;
    if (x !== 0 && Math.abs(x) < 1e-3) return x.toExponential(1);
    if (Math.abs(x) >= 10 ** (digits - 1)) return String(Math.round(x));
    return String(Number(x.toPrecision(digits)));
  }

  function shortMachine(r) {
    const gpu = r.gpu
      .replace(/\((R|TM)\)/g, "")
      .replace(/\s*\(\d+\s*GB\)$/, "")
      .replace(/\s+GPU$/, "")
      .replace(/^(NVIDIA|AMD|Intel|Apple)\s+/, "")
      .replace(/^GeForce\s+/, "");
    const cpu = r.cpu
      .replace(/^\d+th Gen\s+/, "")
      .replace(/^(Intel|AMD|Apple)\s+/, "")
      .replace(/^Core\s+(?=i\d)/, "")
      .replace(/\s+\d+-Core Processor$|\s+Processor$/, "");
    return [r.backend ? `${gpu} (${r.backend})` : gpu, cpu, r.os].filter(Boolean).join(" / ");
  }

  function prepare(r) {
    const ants = r.ants_version && `ANTs ${r.ants_version}${r.ants_build ? ` (${r.ants_build})` : ""}`;
    return {
      ...r,
      machine: shortMachine(r),
      software: [r.fastwarp_version && `FastWarp ${r.fastwarp_version}`, ants].filter(Boolean).join(", "),
      label: r.unit ? `${r.measure} (${r.unit})` : r.measure,
      grid: r.grid_mm === "" ? "" : `${r.grid_mm} mm`,
    };
  }

  function element(tag, props = {}, ...children) {
    const el = Object.assign(document.createElement(tag), props);
    el.append(...children);
    return el;
  }

  function build(rows) {
    const selects = {};
    const state = { column: null, dir: 1 };
    const headRow = element("tr");
    const tbody = element("tbody");
    const count = element("p", { className: "fw-results-count" });
    const headers = new Map(
      COLUMNS.map((c) => {
        const button = element("button", { type: "button" }, c.title);
        const th = element("th", { scope: "col", className: c.num ? "fw-num" : "" }, button);
        button.addEventListener("click", () => {
          state.dir = state.column === c ? -state.dir : 1;
          state.column = c;
          headers.forEach((h) => h.removeAttribute("aria-sort"));
          th.setAttribute("aria-sort", state.dir > 0 ? "ascending" : "descending");
          render();
        });
        return [c, th];
      }),
    );

    const matches = (r, skip) =>
      FILTERS.every(([k]) => k === skip || !selects[k].value || r[k] === selects[k].value);

    function compare(a, b) {
      const key = state.column.sortKey || state.column.key;
      const x = a[key];
      const y = b[key];
      if (x === "" || y === "") return (x === "") - (y === "");
      const d = state.column.num
        ? Number(x) - Number(y)
        : String(x).localeCompare(String(y), undefined, { numeric: true });
      return state.dir * d;
    }

    function cell(r, c) {
      if (c.key === "ci") {
        const parts = r.ci_low === "" ? [] : [`${fmt(r.ci_low)} to`, element("br"), fmt(r.ci_high)];
        return element("td", { className: "fw-num", title: r.ci_low === "" ? "" : `${r.ci_low} to ${r.ci_high}` }, ...parts);
      }
      const raw = r[c.key];
      const text = c.num && !c.exact ? fmt(raw, c.digits) : raw;
      const className = c.num ? "fw-num" : c.wrap ? "fw-wrap" : "";
      return element("td", { className, title: c.num ? raw : "" }, text);
    }

    function render() {
      const shown = rows.filter((r) => matches(r));
      const columns = COLUMNS.filter(
        (c) => !OPTIONAL.has(c.key) || new Set(shown.map((r) => r[c.key])).size > 1,
      );
      if (state.column && !columns.includes(state.column)) {
        headers.get(state.column).removeAttribute("aria-sort");
        state.column = null;
      }
      if (state.column) shown.sort(compare);
      headRow.replaceChildren(...columns.map((c) => headers.get(c)));
      tbody.replaceChildren(...shown.map((r) => element("tr", {}, ...columns.map((c) => cell(r, c)))));
      count.textContent = `${shown.length} of ${rows.length} rows`;
    }

    function update() {
      for (const [k] of FILTERS) {
        const select = selects[k];
        const values = [...new Set(rows.filter((r) => matches(r, k)).map((r) => r[k]))].sort();
        const keep = values.includes(select.value) ? select.value : "";
        select.replaceChildren(new Option("All", ""), ...values.map((v) => new Option(v, v)));
        select.value = keep;
      }
      render();
    }

    const filters = element(
      "div",
      { className: "fw-results-filters" },
      ...FILTERS.map(([k, title]) => {
        selects[k] = element("select");
        selects[k].addEventListener("change", update);
        return element("label", {}, title, selects[k]);
      }),
    );
    const table = element(
      "table",
      { className: "fw-results-table" },
      element("thead", {}, headRow),
      tbody,
    );
    const scroll = element("div", { className: "fw-results-scroll", tabIndex: 0 }, table);
    scroll.setAttribute("role", "region");
    scroll.setAttribute("aria-label", "Benchmark results, scrollable");
    root.prepend(filters, scroll, count);
    update();
  }

  fetch(root.dataset.csv)
    .then((response) => {
      if (!response.ok) throw new Error(response.statusText);
      return response.text();
    })
    .then((text) => build(parseCsv(text).map(prepare)))
    .catch(() => root.prepend(element("p", { className: "fw-results-count" }, "The table could not be loaded.")));
})();
