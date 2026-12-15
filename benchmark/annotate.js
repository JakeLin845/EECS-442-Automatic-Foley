"use strict";

const $ = (id) => document.getElementById(id);
const video = $("video");
const catalogURL = new URL(new URLSearchParams(location.search).get("catalog") ||
    "../data/audio_library/fsd50k/library.csv", location.href);
const storageKey = `foley-events:${catalogURL.pathname}`;
const columns = ["video", "event_id", "start", "end", "acceptable_categories", "action_dependent",
    "is_negative", "split", "annotator", "notes", "acceptable_sfx_ids"];

let catalog = new Map();
let events = [];
let selected = new Set();
let editing = null;
let referenceURL = null;
let referenceName = "";
let stopAt = null;
let preview = null;

function status(message, error = false) {
    $("status").textContent = message;
    $("status").classList.toggle("error", error);
}

function button(label, onClick) {
    const control = document.createElement("button");
    control.type = "button";
    control.textContent = label;
    control.addEventListener("click", onClick);
    return control;
}

function parseCSV(text, required) {
    const rows = [];
    let row = [];
    let field = "";
    let quoted = false;
    text = text.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
    for (let i = 0; i < text.length; i++) {
        const char = text[i];
        if (char === '"' && quoted && text[i + 1] === '"') {
            field += '"';
            i++;
        } else if (char === '"' && (quoted || field === "")) {
            quoted = !quoted;
        } else if (!quoted && (char === "," || char === "\n")) {
            row.push(field);
            field = "";
            if (char === "\n") {
                if (row.some(Boolean)) rows.push(row);
                row = [];
            }
        } else {
            field += char;
        }
    }
    if (quoted) throw new Error("Unclosed quoted CSV field");
    row.push(field);
    if (row.some(Boolean)) rows.push(row);
    const header = rows.shift() || [];
    const missing = required.filter((name) => !header.includes(name));
    if (missing.length) throw new Error(`Missing CSV columns: ${missing.join(", ")}`);
    return rows.map((values, index) => {
        if (values.length !== header.length) throw new Error(`Wrong number of fields in CSV record ${index + 2}`);
        return Object.fromEntries(header.map((name, i) => [name, values[i]]));
    });
}

function encodeCSV(rows) {
    const quote = (value) => {
        const text = String(value ?? "");
        return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
    };
    return [columns.join(","), ...rows.map((row) => columns.map((name) => quote(row[name])).join(","))]
        .join("\r\n") + "\r\n";
}

function saveDraft(message) {
    try {
        localStorage.setItem(storageKey, encodeCSV(events));
        status(message);
    } catch {
        status(`${message} Browser storage is unavailable. Export CSV to keep your work.`, true);
    }
    renderEvents();
}

function videoNameValid(name) {
    return name && !/[\\/:]/.test(name) && name !== "." && name !== "..";
}

function eventTimes(startValue, endValue) {
    const start = Number(startValue);
    const end = Number(endValue);
    if (!startValue.trim() || !endValue.trim() || !Number.isFinite(end) || !(0 <= start && start < end)) {
        throw new Error("Enter times with 0 ≤ start < end.");
    }
    return [start, end];
}

function readEvents(text) {
    const next = parseCSV(text, ["video", "event_id", "start", "end", "is_negative", "split"]);
    const keys = new Set();
    const splits = new Map();
    for (const row of next) {
        const name = row.video.trim();
        const id = row.event_id.trim();
        const key = JSON.stringify([name, id]);
        eventTimes(row.start, row.end);
        if (!videoNameValid(name) || !id || keys.has(key) || !["dev", "test"].includes(row.split) ||
            !["0", "1"].includes(row.is_negative)) {
            throw new Error(`Invalid or duplicate event ${name}/${id}`);
        }
        if (splits.has(name) && splits.get(name) !== row.split) throw new Error(`${name} appears in both splits`);
        const ids = (row.acceptable_sfx_ids || "").split("|").map((s) => s.trim()).filter(Boolean);
        const unknown = ids.find((s) => !catalog.has(s));
        if (unknown) throw new Error(`Unknown sound ID ${unknown} in ${name}/${id}`);
        if (row.is_negative === "1" && ids.length) throw new Error(`Silent interval ${name}/${id} has sound IDs`);
        keys.add(key);
        splits.set(name, row.split);
        row.video = name;
        row.event_id = id;
        row.acceptable_sfx_ids = [...new Set(ids)].join("|");
    }
    return next;
}

function toggleSound(id) {
    if (selected.has(id)) selected.delete(id);
    else selected.add(id);
    renderSelection();
    const control = [...$("sounds").querySelectorAll("button[data-sfx-id]")]
        .find((item) => item.dataset.sfxId === id);
    if (control) setSelectButton(control, id);
}

function renderSelection() {
    $("selected-count").textContent = `${selected.size} selected`;
    $("selected-sounds").replaceChildren(...[...selected].map((id) => {
        const item = document.createElement("li");
        const control = button(`${id} ×`, () => toggleSound(id));
        control.setAttribute("aria-label", `Remove ${id}`);
        item.append(control);
        return item;
    }));
}

function setSelectButton(control, id) {
    const active = selected.has(id);
    control.textContent = active ? "Selected" : "Select";
    control.setAttribute("aria-pressed", String(active));
    control.disabled = $("negative").checked;
}

async function audition(sound, control) {
    if (preview?.control === control && !preview.audio.paused) {
        preview.audio.pause();
        return;
    }
    preview?.audio.pause();
    video.pause();
    const audio = new Audio(new URL(sound.file, catalogURL));
    preview = {audio, control};
    control.textContent = "Stop";
    const reset = () => { control.textContent = "Listen"; };
    audio.addEventListener("pause", reset, {once: true});
    audio.addEventListener("ended", reset, {once: true});
    try {
        await audio.play();
    } catch {
        reset();
        if (preview?.audio === audio) status(`Could not play ${sound.sfx_id}. Check its file in the catalog.`, true);
    }
}

function renderCatalog() {
    preview?.audio.pause();
    preview = null;
    const terms = $("search").value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    const category = $("category").value;
    const matches = [...catalog.values()].filter((sound) => (!category || sound.category === category) &&
        terms.every((term) => sound.search.includes(term)));
    const limit = 60;
    $("catalog-summary").textContent = matches.length > limit
        ? `Showing ${limit} of ${matches.length} matches. Search or filter to narrow the list.`
        : `${matches.length} matching effects`;
    $("sounds").replaceChildren(...matches.slice(0, limit).map((sound) => {
        const item = document.createElement("li");
        item.className = "sound-row";
        const description = document.createElement("div");
        description.className = "fill";
        description.textContent = sound.description;
        const info = document.createElement("small");
        info.textContent = `${sound.category} · ${sound.sfx_id}`;
        description.append(info);
        const listen = button("Listen", () => audition(sound, listen));
        listen.setAttribute("aria-label", `Listen to ${sound.sfx_id}`);
        const select = button("Select", () => toggleSound(sound.sfx_id));
        select.dataset.sfxId = sound.sfx_id;
        select.setAttribute("aria-label", `Select ${sound.sfx_id}`);
        setSelectButton(select, sound.sfx_id);
        item.append(description, listen, select);
        return item;
    }));
}

function resetEvent() {
    editing = null;
    for (const id of ["start", "end", "notes"]) $(id).value = "";
    $("action-dependent").checked = false;
    $("negative").checked = false;
    $("video-name").readOnly = false;
    $("save").textContent = "Save event";
    selected.clear();
    renderSelection();
    renderCatalog();
}

function setVideoName(name) {
    $("video-name").value = name;
    const previous = events.find((event) => event.video === name.trim());
    if (previous) $("split").value = previous.split;
    renderEvents();
}

function editEvent(event) {
    editing = event;
    setVideoName(event.video);
    $("video-name").readOnly = true;
    for (const id of ["start", "end", "annotator", "notes"]) $(id).value = event[id] || "";
    $("action-dependent").checked = event.action_dependent === "1";
    $("negative").checked = event.is_negative === "1";
    selected = new Set(event.acceptable_sfx_ids.split("|").filter(Boolean));
    $("save").textContent = "Update event";
    renderSelection();
    renderCatalog();
    $("start").focus();
    status(`Editing ${event.video}/${event.event_id}. Check that the open reference matches this event.`);
}

function renderEvents() {
    const name = $("video-name").value.trim();
    const visible = events.filter((event) => $("all-events").checked || event.video === name);
    $("event-summary").textContent = `${visible.length} shown · ${events.length} saved`;
    $("export").disabled = events.length === 0;
    $("saved-events").replaceChildren(...visible.map((event) => {
        const item = document.createElement("li");
        item.className = "event-row";
        const description = document.createElement("div");
        description.className = "fill";
        description.textContent = `${event.video} / ${event.event_id} · ${event.start}–${event.end} s · ${event.split}`;
        const effects = document.createElement("small");
        effects.textContent = event.is_negative === "1" ? "Silent interval" :
            event.acceptable_sfx_ids.replaceAll("|", ", ") || "Needs acceptable sound IDs";
        description.append(effects);
        const controls = document.createElement("div");
        controls.className = "actions";
        controls.append(button("Edit", () => editEvent(event)), button("Delete", () => {
            if (!confirm(`Delete ${event.video}/${event.event_id}?`)) return;
            events = events.filter((saved) => saved !== event);
            if (editing === event) resetEvent();
            saveDraft("Event deleted.");
        }));
        item.append(description, controls);
        return item;
    }));
}

function nextId(name) {
    const used = new Set(events.filter((event) => event.video === name).map((event) => event.event_id));
    let number = 1;
    while (used.has(`e${number}`)) number++;
    return `e${number}`;
}

$("event-form").addEventListener("submit", (submit) => {
    submit.preventDefault();
    const name = $("video-name").value.trim();
    const split = $("split").value;
    const negative = $("negative").checked;
    try {
        if (!videoNameValid(name)) throw new Error("Enter the silent video's filename, without a folder.");
        const [start, end] = eventTimes($("start").value, $("end").value);
        if (Number.isFinite(video.duration) && end > video.duration + 0.001) {
            throw new Error("The interval exceeds the reference video duration.");
        }
        if (!negative && !selected.size) throw new Error("Select at least one acceptable sound effect.");
        if (events.some((event) => event !== editing && event.video === name && event.split !== split)) {
            throw new Error("Use the same split for every event in this video.");
        }
        const ids = negative ? [] : [...selected];
        const row = {
            video: name, event_id: editing?.event_id || nextId(name), start, end,
            acceptable_categories: [...new Set(ids.map((id) => catalog.get(id).category))].filter(Boolean).join("|"),
            action_dependent: $("action-dependent").checked ? "1" : "0", is_negative: negative ? "1" : "0",
            split, annotator: $("annotator").value.trim(), notes: $("notes").value,
            acceptable_sfx_ids: ids.join("|")
        };
        if (editing) events[events.indexOf(editing)] = row;
        else events.push(row);
        resetEvent();
        saveDraft(`Saved ${name}/${row.event_id}.`);
    } catch (error) {
        status(error.message, true);
    }
});

$("video-file").addEventListener("change", (change) => {
    const [file] = change.target.files;
    if (!file) return;
    change.target.value = "";
    const switching = !editing && referenceName && referenceName !== file.name;
    const unsaved = selected.size || ["start", "end", "notes"].some((id) => $(id).value);
    if (switching && unsaved && !confirm("Open another video and discard this unsaved event?")) return;
    video.pause();
    preview?.audio.pause();
    stopAt = null;
    if (referenceURL) URL.revokeObjectURL(referenceURL);
    referenceURL = URL.createObjectURL(file);
    referenceName = file.name;
    $("reference-name").textContent = file.name;
    video.src = referenceURL;
    if (switching) resetEvent();
    if (switching || !$("video-name").value.trim()) setVideoName(file.name);
    status("Check that the silent video filename matches this reference before saving.");
});

function updateClock() {
    const duration = Number.isFinite(video.duration) ? `${video.duration.toFixed(3)} s` : "—";
    $("clock").textContent = `${video.currentTime.toFixed(3)} s / ${duration}`;
    if (stopAt !== null && video.currentTime >= stopAt) {
        const end = stopAt;
        stopAt = null;
        video.pause();
        video.currentTime = end;
    }
}

for (const type of ["timeupdate", "loadedmetadata", "durationchange"]) video.addEventListener(type, updateClock);
video.addEventListener("play", () => preview?.audio.pause());
video.addEventListener("pause", () => { stopAt = null; });
video.addEventListener("error", () => status("Could not play this reference video. Try MP4 (H.264) or WebM.", true));

function mark(id) {
    if (video.readyState) $(id).value = video.currentTime.toFixed(3);
    else status("Open a reference video to mark its current time.", true);
}

function nudge(delta) {
    if (!video.readyState) return;
    video.pause();
    video.currentTime = Math.max(0, Math.min(video.duration, video.currentTime + delta));
}

$("back").addEventListener("click", () => nudge(-0.1));
$("forward").addEventListener("click", () => nudge(0.1));
$("mark-start").addEventListener("click", () => mark("start"));
$("mark-end").addEventListener("click", () => mark("end"));
$("play-event").addEventListener("click", async () => {
    try {
        if (!video.readyState) throw new Error("Open a reference video to play an interval.");
        const [start, end] = eventTimes($("start").value, $("end").value);
        if (end > video.duration + 0.001) throw new Error("The interval exceeds the reference video duration.");
        video.currentTime = start;
        stopAt = Math.min(end, video.duration);
        await video.play();
    } catch (error) {
        stopAt = null;
        status(error.message, true);
    }
});

document.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.altKey || event.metaKey || event.target.closest?.("input, select, textarea, [contenteditable]")) return;
    const key = event.key.toLowerCase();
    if (key === "i" || key === "o") mark(key === "i" ? "start" : "end");
});

$("clear").addEventListener("click", resetEvent);
$("video-name").addEventListener("change", () => setVideoName($("video-name").value.trim()));
$("all-events").addEventListener("change", renderEvents);
$("search").addEventListener("input", renderCatalog);
$("category").addEventListener("change", renderCatalog);
$("negative").addEventListener("change", () => {
    if ($("negative").checked) selected.clear();
    renderSelection();
    renderCatalog();
});

$("export").addEventListener("click", () => {
    const url = URL.createObjectURL(new Blob([encodeCSV(events)], {type: "text/csv;charset=utf-8"}));
    const link = document.createElement("a");
    link.href = url;
    link.download = "events.csv";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
});

$("import").addEventListener("change", async (change) => {
    const [file] = change.target.files;
    if (!file) return;
    try {
        const imported = readEvents(await file.text());
        if (events.length && !confirm(`Replace the ${events.length} saved events with ${file.name}?`)) return;
        events = imported;
        resetEvent();
        $("all-events").checked = true;
        saveDraft(`Imported ${events.length} events from ${file.name}.`);
    } catch (error) {
        status(error.message, true);
    } finally {
        change.target.value = "";
    }
});

async function initialize() {
    $("import").disabled = true;
    $("save").disabled = true;
    renderEvents();
    try {
        if (catalogURL.origin !== location.origin) throw new Error("Use a catalog CSV served from this repository.");
        const response = await fetch(catalogURL);
        if (!response.ok) throw new Error(`Catalog returned HTTP ${response.status}`);
        const rows = parseCSV(await response.text(), ["sfx_id", "file", "description", "category"]);
        const sounds = new Map();
        for (const sound of rows) {
            sound.sfx_id = sound.sfx_id.trim();
            if (!sound.sfx_id || !sound.file || !sound.description.trim() || sounds.has(sound.sfx_id)) {
                throw new Error(`Invalid catalog row for ${sound.sfx_id || "a missing sound ID"}`);
            }
            sound.search = [sound.description, sound.category.replaceAll("_", " "), sound.category,
                sound.source_title, sound.sfx_id].join(" ").toLowerCase();
            sounds.set(sound.sfx_id, sound);
        }
        if (!sounds.size) throw new Error("The catalog has no sound effects");
        catalog = sounds;
        const categories = [...new Set(rows.map((sound) => sound.category).filter(Boolean))].sort();
        $("category").append(...categories.map((category) => new Option(category.replaceAll("_", " "), category)));
        renderCatalog();
        $("import").disabled = false;
        $("save").disabled = false;
    } catch (error) {
        $("catalog-summary").textContent = "Catalog unavailable. Serve the repository over HTTP and reload this page.";
        status(error.message, true);
        return;
    }
    try {
        const draft = localStorage.getItem(storageKey);
        if (draft) {
            events = readEvents(draft);
            $("all-events").checked = true;
            renderEvents();
            status(`Restored ${events.length} saved events from this browser.`);
        }
    } catch (error) {
        status(`Could not restore the local draft. ${error.message}`, true);
    }
}

initialize();
