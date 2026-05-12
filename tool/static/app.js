/* FallibleUser tool UI */

const API = "";
const WEIGHT_SUM_EPS = 1e-5;
const MODAL_FEEDBACK_MS = 2500;
const LS_FALLIBLE_PRESETS = "fallible_custom_presets";
const DEFAULT_SEED = 42;
let runDefaultExp = "dfs_init_ctx_gate";
let activeRunJobId = null;
let taskTypesCache = [];
let dataSplitReclamp = null;
let datasetDeletePendingPath = null;

function langIsZh() {
  return getLs("lang", "en") === "zh";
}

function pickApiError(payload) {
  const j = payload || {};
  if (!j || typeof j !== "object") return "";
  return langIsZh() ? String(j.error_zh || j.error || "") : String(j.error || j.error_zh || "");
}

function taskTypeDisplayName(meta) {
  if (!meta) return "";
  if (langIsZh()) return meta.display_name || meta.id || "";
  return (meta.display_name_en || meta.display_name || meta.id || "").trim();
}

function taskDisabledBannerText(meta) {
  if (!meta) return "";
  if (meta.is_supported) return "";
  if (langIsZh()) return meta.disabled_reason || t("taskTypeDisabledBanner");
  return meta.disabled_reason_en || meta.disabled_reason || t("taskTypeDisabledBanner");
}

function localizedTypeLabelForSummary(sm) {
  const meta = taskTypesCache.find((x) => x && x.id === (sm.task_type || ""));
  if (meta) return taskTypeDisplayName(meta);
  if (langIsZh()) return sm.task_type_display_name || "";
  return (sm.task_type_display_name_en || sm.task_type_display_name || "").trim();
}

function localizedTypeLabelForTask(task) {
  const meta = taskTypesCache.find((x) => x && x.id === (task.task_type || ""));
  if (meta) return taskTypeDisplayName(meta);
  if (langIsZh()) return task.task_type_display_name || "";
  return (task.task_type_display_name_en || task.task_type_display_name || "").trim();
}

/** Align with tool/utils.py summarize_metrics `results_view`. */
function resultsViewFromTaskType(taskType) {
  const id = String(taskType || "").trim();
  if (id === "code_clarification__codeclarqa") return "codeclarqa";
  if (id === "code_requirement_clarification__clarifygpt") return "clarifygpt";
  return "default";
}

function selectedRunTaskType() {
  const el = document.getElementById("f_task_type");
  return (el && el.value) ? el.value : "requirements_elicitation__reqelicitgym";
}

const MODEL_ROLE_ORDER = ["interviewer", "judge", "user"];

function modelRoleLabel(role) {
  if (role === "interviewer") return t("modelRoleInterviewer");
  if (role === "judge") return t("modelRoleJudge");
  return t("modelRoleUser");
}

function getSettingsModelRolesForTaskType(taskTypeId) {
  const id = (taskTypeId || "").trim();
  const meta = taskTypesCache.find((x) => x && x.id === id);
  const raw = Array.isArray(meta && meta.settings_model_roles) ? meta.settings_model_roles : [];
  const allow = new Set(MODEL_ROLE_ORDER);
  const roles = MODEL_ROLE_ORDER.filter((r) => raw.includes(r) && allow.has(r));
  return roles.length ? roles : ["user"];
}

function syncRunAdvancedTempsUi() {
  const roles = getSettingsModelRolesForTaskType(selectedRunTaskType());
  [
    ["wrap_run_temp_interviewer", "interviewer"],
    ["wrap_run_temp_judge", "judge"],
    ["wrap_run_temp_user", "user"],
  ].forEach(([eid, role]) => {
    const el = document.getElementById(eid);
    if (!el) return;
    el.classList.toggle("hidden", !roles.includes(role));
  });
  syncAdvClarifygptBlockVisibility();
  syncAdvCodeclarqaBlockVisibility();
}

function syncAdvCodeclarqaBlockVisibility() {
  const block = document.getElementById("adv_codeclarqa_block");
  if (!block) return;
  const show = selectedRunTaskType() === "code_clarification__codeclarqa";
  block.classList.toggle("hidden", !show);
}

function syncAdvClarifygptBlockVisibility() {
  const block = document.getElementById("adv_clarifygpt_block");
  if (!block) return;
  const show = selectedRunTaskType() === "code_requirement_clarification__clarifygpt";
  block.classList.toggle("hidden", !show);
}

let guiConfigCache = {};

const modalFeedbackTimers = new WeakMap();

function flashModalSaveFeedback(el, message, clearAfterMs = MODAL_FEEDBACK_MS) {
  if (!el) return;
  const prev = modalFeedbackTimers.get(el);
  if (prev) clearTimeout(prev);
  modalFeedbackTimers.delete(el);
  el.classList.remove("modal-save-feedback--active");
  el.textContent = message || "";
  if (message && clearAfterMs > 0) {
    el.classList.add("modal-save-feedback--active");
  }
  if (!message || clearAfterMs <= 0) return;
  const tid = setTimeout(() => {
    el.textContent = "";
    el.classList.remove("modal-save-feedback--active");
    modalFeedbackTimers.delete(el);
  }, clearAfterMs);
  modalFeedbackTimers.set(el, tid);
}

function renderAdvCredentialMount() {
  const mount = document.getElementById("advCredMount");
  if (!mount) return;
  const roles = getSettingsModelRolesForTaskType(selectedRunTaskType());
  mount.innerHTML = "";
  roles.forEach((role) => {
    const fs = document.createElement("fieldset");
    fs.className = "adv-role-fieldset";
    const leg = document.createElement("legend");
    leg.textContent = modelRoleLabel(role);
    fs.appendChild(leg);
    const grid = document.createElement("div");
    grid.className = "form-grid form-grid--tight";
    const modelLabel = role === "interviewer" ? t("model") : role === "judge" ? t("judgeModel") : t("userModel");
    grid.innerHTML = `
      <div><label>${t("apiKey")}</label><input type="password" id="adv_key_${role}" autocomplete="off" /></div>
      <div><label>${t("baseUrl")}</label><input type="text" id="adv_url_${role}" /></div>
      <div class="adv-model-row">
        <label>${modelLabel}</label>
        <div class="adv-model-inline">
          <input type="text" id="adv_model_${role}" />
          <button type="button" class="secondary" data-test-api-role="${role}" data-i18n="testApi">Test API</button>
          <span class="muted test-api-result" id="testApiResultAdv_${role}"></span>
        </div>
      </div>
    `;
    fs.appendChild(grid);
    mount.appendChild(fs);
  });
}

function readCredentialsFromAdvForm() {
  const roles = getSettingsModelRolesForTaskType(selectedRunTaskType());
  const out = {};
  roles.forEach((role) => {
    const kEl = document.getElementById(`adv_key_${role}`);
    const uEl = document.getElementById(`adv_url_${role}`);
    const mEl = document.getElementById(`adv_model_${role}`);
    out[role] = {
      api_key: kEl ? kEl.value : "",
      base_url: uEl ? uEl.value : "",
      model: mEl ? mEl.value : "",
    };
  });
  return out;
}

function readCredentialsMergedForSave() {
  const tt = selectedRunTaskType();
  const roles = getSettingsModelRolesForTaskType(tt);
  const fromDom = readCredentialsFromAdvForm();
  const cached = guiConfigCache[tt]?.credentials || {};
  const out = {};
  roles.forEach((r) => {
    const d = fromDom[r] || {};
    const c = cached[r] || {};
    out[r] = {
      api_key: (d.api_key || "").trim() || (c.api_key || "").trim(),
      base_url: (d.base_url || "").trim() || (c.base_url || "").trim(),
      model: (d.model || "").trim() || (c.model || "").trim(),
    };
  });
  return out;
}

function writeCredentialsToAdvForm(creds) {
  if (!creds || typeof creds !== "object") return;
  const roles = getSettingsModelRolesForTaskType(selectedRunTaskType());
  roles.forEach((role) => {
    const block = creds[role];
    if (!block || typeof block !== "object") return;
    const kEl = document.getElementById(`adv_key_${role}`);
    const u = document.getElementById(`adv_url_${role}`);
    const m = document.getElementById(`adv_model_${role}`);
    if (kEl) kEl.value = block.api_key != null ? String(block.api_key) : "";
    if (u) u.value = block.base_url != null ? String(block.base_url) : "";
    if (m) m.value = block.model != null ? String(block.model) : "";
  });
}

function applyAdvancedJsonToForm(adv) {
  if (!adv || typeof adv !== "object") return;
  const map = [
    ["f_maxsteps", "max_steps"],
    ["f_temp", "temperature"],
    ["f_jtemp", "judge_temperature"],
    ["f_utemp", "user_temperature"],
    ["f_maxtok", "max_tokens"],
    ["f_timeout", "timeout"],
  ];
  map.forEach(([eid, k]) => {
    const el = document.getElementById(eid);
    if (!el || adv[k] === undefined || adv[k] === null) return;
    el.value = String(adv[k]);
  });
  const seedS = document.getElementById("f_seed_sampling");
  const seedF = document.getElementById("f_seed_fallible");
  if (seedS && adv.seed !== undefined && adv.seed !== null) seedS.value = String(adv.seed);
  if (seedF) {
    const fs = adv.fallible_seed !== undefined && adv.fallible_seed !== null ? adv.fallible_seed : adv.seed;
    if (fs !== undefined && fs !== null) seedF.value = String(fs);
  }
  applyPersistedRunSampleFromAdvanced(adv);
  const iv = document.getElementById("cg_inference_type");
  if (iv && adv.clarifygpt_inference_type != null) iv.value = String(adv.clarifygpt_inference_type);
  const r = document.getElementById("cg_regen_askcq");
  if (r) r.checked = !!adv.regenerate_askcq;
  const ollm = document.getElementById("cg_oracle_llm");
  if (ollm) ollm.checked = !!adv.oracle_from_llm;
  const nsyn = document.getElementById("cg_no_synth");
  if (nsyn) nsyn.checked = !!adv.no_synthesize;
  const mbs = document.getElementById("cg_mbpp_source");
  if (mbs && adv.mbpp_source_jsonl != null) mbs.value = String(adv.mbpp_source_jsonl);
  const mbp = document.getElementById("cg_mbpp_predict");
  if (mbp && adv.mbpp_predict_jsonl != null) mbp.value = String(adv.mbpp_predict_jsonl);
  const xt = document.getElementById("cg_exec_timeout");
  if (xt && adv.exec_timeout != null && !Number.isNaN(Number(adv.exec_timeout))) xt.value = String(adv.exec_timeout);
  const im = document.getElementById("cg_iv_maxtok");
  if (im && adv.interviewer_max_tokens != null) im.value = String(adv.interviewer_max_tokens);
  const ccg = document.getElementById("cc_codegen_eval");
  if (ccg && adv.codeclarqa_codegen_eval != null) ccg.checked = !!adv.codeclarqa_codegen_eval;
  const ccp = document.getElementById("cc_predictions_path");
  if (ccp && adv.codeclarqa_predictions != null) ccp.value = String(adv.codeclarqa_predictions);
}

function readAdvancedJsonFromForm() {
  let ivMt = parseInt(document.getElementById("cg_iv_maxtok")?.value ?? "2048", 10);
  if (Number.isNaN(ivMt)) ivMt = 2048;
  let ex = parseFloat(document.getElementById("cg_exec_timeout")?.value ?? "0.1");
  if (Number.isNaN(ex)) ex = 0.1;
  const out = {
    max_steps: parseInt(document.getElementById("f_maxsteps")?.value ?? "20", 10),
    seed: parseInt(document.getElementById("f_seed_sampling")?.value ?? String(DEFAULT_SEED), 10),
    fallible_seed: parseInt(document.getElementById("f_seed_fallible")?.value ?? String(DEFAULT_SEED), 10),
    temperature: parseFloat(document.getElementById("f_temp")?.value ?? "0"),
    judge_temperature: parseFloat(document.getElementById("f_jtemp")?.value ?? "0"),
    user_temperature: parseFloat(document.getElementById("f_utemp")?.value ?? "0.2"),
    max_tokens: parseInt(document.getElementById("f_maxtok")?.value ?? "1024", 10),
    timeout: parseFloat(document.getElementById("f_timeout")?.value ?? "120"),
    clarifygpt_inference_type: (document.getElementById("cg_inference_type")?.value ?? "three_shot").trim(),
    interviewer_temperature: parseFloat(document.getElementById("f_temp")?.value ?? "0"),
    interviewer_max_tokens: ivMt,
    regenerate_askcq: !!(document.getElementById("cg_regen_askcq")?.checked),
    oracle_from_llm: !!(document.getElementById("cg_oracle_llm")?.checked),
    no_synthesize: !!(document.getElementById("cg_no_synth")?.checked),
    mbpp_source_jsonl: (document.getElementById("cg_mbpp_source")?.value ?? "").trim(),
    mbpp_predict_jsonl: (document.getElementById("cg_mbpp_predict")?.value ?? "").trim(),
    exec_timeout: ex,
    codeclarqa_codegen_eval: !!(document.getElementById("cc_codegen_eval")?.checked),
    codeclarqa_predictions: (document.getElementById("cc_predictions_path")?.value ?? "").trim(),
  };
  const rsm = getRunModeAndSample();
  if (!rsm.error) {
    out.run_mode = rsm.mode;
    if (rsm.sample_n != null) out.run_sample_n = rsm.sample_n;
  }
  return out;
}

function applyPersistedRunSampleFromAdvanced(adv) {
  if (!adv || typeof adv !== "object") return;
  if (adv.run_mode === "full") {
    const cb = document.getElementById("f_sample_full");
    if (cb) cb.checked = true;
    syncSampleFullUi();
  } else if (adv.run_mode === "sample" && adv.run_sample_n != null && adv.run_sample_n !== "") {
    const cb = document.getElementById("f_sample_full");
    const fn = document.getElementById("f_sample_n");
    if (cb) cb.checked = false;
    if (fn) fn.value = String(adv.run_sample_n);
    syncSampleFullUi();
  }
}

async function refreshGuiConfigCache(taskTypeId) {
  const tt = taskTypeId || selectedRunTaskType();
  if (!tt) return;
  try {
    const r = await fetch(`${API}/api/gui-config/run/${encodeURIComponent(tt)}`);
    const d = await r.json();
    if (d.ok) {
      guiConfigCache[tt] = { credentials: d.credentials || {}, advanced: d.advanced || {} };
      applyPersistedRunSampleFromAdvanced(d.advanced || {});
    }
  } catch {
    guiConfigCache[tt] = guiConfigCache[tt] || { credentials: {}, advanced: {} };
  }
  updateApiConfigStatus();
  updateRewriteApiConfigStatus();
}

function updateApiConfigStatus() {
  const el = document.getElementById("apiConfigStatus");
  if (!el) return;
  const tt = selectedRunTaskType();
  const meta = taskTypesCache.find((x) => x && x.id === tt);
  el.classList.remove("api-config-status--ok", "api-config-status--err", "api-config-status--na");
  if (!meta || !meta.is_supported) {
    el.classList.add("api-config-status--na");
    el.textContent = t("apiConfigNa");
    return;
  }
  const creds = credentialsForRun();
  const roles = getSettingsModelRolesForTaskType(tt);
  const ok = roles.every((r) => {
    const b = creds[r] || {};
    return (b.api_key || "").trim() && (b.model || "").trim();
  });
  if (ok) {
    el.classList.add("api-config-status--ok");
    el.textContent = t("apiConfigOk");
  } else {
    el.classList.add("api-config-status--err");
    el.textContent = t("apiConfigErr");
  }
}

async function loadGuiConfigIntoAdvancedModal() {
  const tt = selectedRunTaskType();
  await refreshGuiConfigCache(tt);
  const cached = guiConfigCache[tt];
  if (cached && cached.advanced) applyAdvancedJsonToForm(cached.advanced);
  try {
    const r = await fetch(`${API}/api/gui-config/run/${encodeURIComponent(tt)}`);
    const d = await r.json();
    if (d.ok) {
      if (d.advanced) applyAdvancedJsonToForm(d.advanced);
      guiConfigCache[tt] = { credentials: d.credentials || {}, advanced: d.advanced || {} };
    }
  } catch (e) {
    console.warn("loadGuiConfigIntoAdvancedModal", e);
  }
  syncRunAdvancedTempsUi();
  syncSampleFullUi();
  try {
    applyI18n(document.getElementById("modalAdvancedRun") || document.body);
  } catch (e) {
    console.warn("applyI18n advanced", e);
  }
  bindSamplePresetButtons();
  updateApiConfigStatus();
}

async function loadGuiConfigIntoApiModal() {
  const tt = selectedRunTaskType();
  renderAdvCredentialMount();
  await refreshGuiConfigCache(tt);
  const cached = guiConfigCache[tt];
  if (cached && cached.credentials) writeCredentialsToAdvForm(cached.credentials);
  try {
    const r = await fetch(`${API}/api/gui-config/run/${encodeURIComponent(tt)}`);
    const d = await r.json();
    if (d.ok) {
      if (d.credentials) writeCredentialsToAdvForm(d.credentials);
      guiConfigCache[tt] = { credentials: d.credentials || {}, advanced: d.advanced || {} };
    }
  } catch (e) {
    console.warn("loadGuiConfigIntoApiModal", e);
  }
  try {
    applyI18n(document.getElementById("modalApiConfig") || document.body);
  } catch (e) {
    console.warn("applyI18n api modal", e);
  }
  updateApiConfigStatus();
}

function getUserBlockForRewrite() {
  const tt = selectedRunTaskType();
  const u = guiConfigCache[tt]?.credentials?.user;
  if (u && (u.api_key || u.model)) return u;
  const k = document.getElementById("adv_key_user");
  if (k) {
    return {
      api_key: document.getElementById("adv_key_user")?.value || "",
      base_url: document.getElementById("adv_url_user")?.value || "",
      model: document.getElementById("adv_model_user")?.value || "",
    };
  }
  return { api_key: "", base_url: "", model: "" };
}

const LS_REWRITE_API = "fallible_tool_rewrite_llm_v1";

function readRewriteConfigFromForm() {
  let max_tokens = parseInt(document.getElementById("rw_cfg_maxtok")?.value ?? "1024", 10);
  if (Number.isNaN(max_tokens)) max_tokens = 1024;
  let user_temperature = parseFloat(document.getElementById("rw_cfg_utemp")?.value ?? "0.2");
  if (Number.isNaN(user_temperature)) user_temperature = 0.2;
  let timeout = parseFloat(document.getElementById("rw_cfg_timeout")?.value ?? "120");
  if (Number.isNaN(timeout)) timeout = 120;
  return {
    api_key: document.getElementById("rw_cfg_api_key")?.value ?? "",
    base_url: document.getElementById("rw_cfg_base_url")?.value ?? "",
    model: document.getElementById("rw_cfg_model")?.value ?? "",
    user_temperature,
    max_tokens,
    timeout,
  };
}

function writeRewriteConfigToForm(cfg) {
  if (!cfg || typeof cfg !== "object") return;
  const kEl = document.getElementById("rw_cfg_api_key");
  const uEl = document.getElementById("rw_cfg_base_url");
  const mEl = document.getElementById("rw_cfg_model");
  const utEl = document.getElementById("rw_cfg_utemp");
  const mtEl = document.getElementById("rw_cfg_maxtok");
  const toEl = document.getElementById("rw_cfg_timeout");
  if (kEl && cfg.api_key != null) kEl.value = String(cfg.api_key);
  if (uEl && cfg.base_url != null) uEl.value = String(cfg.base_url);
  if (mEl && cfg.model != null) mEl.value = String(cfg.model);
  if (utEl && cfg.user_temperature != null && !Number.isNaN(Number(cfg.user_temperature))) {
    utEl.value = String(cfg.user_temperature);
  }
  if (mtEl && cfg.max_tokens != null) mtEl.value = String(cfg.max_tokens);
  if (toEl && cfg.timeout != null) toEl.value = String(cfg.timeout);
}

function loadRewriteApiFromStorage() {
  try {
    const raw = localStorage.getItem(LS_REWRITE_API);
    if (!raw) return null;
    const o = JSON.parse(raw);
    return o && typeof o === "object" ? o : null;
  } catch {
    return null;
  }
}

function saveRewriteApiToStorage(cfg) {
  try {
    localStorage.setItem(LS_REWRITE_API, JSON.stringify(cfg));
  } catch { /* empty */ }
}

function seedRewriteFormFromRunDefaults() {
  const tt = selectedRunTaskType();
  const u = guiConfigCache[tt]?.credentials?.user || {};
  const adv = guiConfigCache[tt]?.advanced || {};
  const ut = adv.user_temperature != null && !Number.isNaN(Number(adv.user_temperature))
    ? Number(adv.user_temperature)
    : parseFloat(document.getElementById("f_utemp")?.value ?? "0.2");
  let maxTok = adv.max_tokens != null ? parseInt(String(adv.max_tokens), 10) : parseInt(document.getElementById("f_maxtok")?.value ?? "1024", 10);
  if (Number.isNaN(maxTok)) maxTok = 1024;
  const to = adv.timeout != null && !Number.isNaN(Number(adv.timeout))
    ? Number(adv.timeout)
    : parseFloat(document.getElementById("f_timeout")?.value ?? "120");
  writeRewriteConfigToForm({
    api_key: u.api_key != null ? String(u.api_key) : "",
    base_url: u.base_url != null ? String(u.base_url) : "",
    model: u.model != null ? String(u.model) : "",
    user_temperature: ut,
    max_tokens: maxTok,
    timeout: Number.isNaN(to) ? 120 : to,
  });
}

function hydrateRewriteApiFormInitial() {
  const stored = loadRewriteApiFromStorage();
  if (stored && (String(stored.api_key || "").trim() || String(stored.model || "").trim())) {
    writeRewriteConfigToForm(stored);
  } else {
    seedRewriteFormFromRunDefaults();
  }
  updateRewriteApiConfigStatus();
}

function readRewriteModelForRequest() {
  const rw = readRewriteConfigFromForm();
  if ((rw.api_key || "").trim() && (rw.model || "").trim()) return rw;
  const ub = getUserBlockForRewrite();
  let max_tokens = parseInt(document.getElementById("f_maxtok")?.value ?? "1024", 10);
  if (Number.isNaN(max_tokens)) max_tokens = 1024;
  let user_temperature = parseFloat(document.getElementById("f_utemp")?.value ?? "0.2");
  if (Number.isNaN(user_temperature)) user_temperature = 0.2;
  let timeout = parseFloat(document.getElementById("f_timeout")?.value ?? "120");
  if (Number.isNaN(timeout)) timeout = 120;
  return {
    api_key: ub.api_key || "",
    base_url: ub.base_url || "",
    model: (ub.model || "").trim(),
    user_temperature,
    max_tokens,
    timeout,
  };
}

function updateRewriteApiConfigStatus() {
  const el = document.getElementById("rewriteApiConfigStatus");
  if (!el) return;
  const r = readRewriteModelForRequest();
  const ok = !!(String(r.api_key || "").trim() && String(r.model || "").trim());
  el.classList.remove("api-config-status--ok", "api-config-status--err", "api-config-status--na");
  if (ok) {
    el.classList.add("api-config-status--ok");
    el.textContent = t("apiConfigOk");
  } else {
    el.classList.add("api-config-status--err");
    el.textContent = t("apiConfigErr");
  }
}

async function loadGuiConfigIntoRewriteApiModal() {
  await refreshGuiConfigCache(selectedRunTaskType());
  const stored = loadRewriteApiFromStorage();
  if (stored && (String(stored.api_key || "").trim() || String(stored.model || "").trim())) {
    writeRewriteConfigToForm(stored);
  } else {
    seedRewriteFormFromRunDefaults();
  }
  try {
    applyI18n(document.getElementById("modalRewriteApiConfig") || document.body);
  } catch (e) {
    console.warn("applyI18n rewrite api modal", e);
  }
  const fb = document.getElementById("rewriteApiSaveFeedback");
  if (fb) fb.textContent = "";
  updateRewriteApiConfigStatus();
}

async function loadTaskTypesUi() {
  const err = document.getElementById("taskTypeErr");
  if (err) err.textContent = "";
  try {
    const r = await fetch(`${API}/api/task-types`);
    const raw = await r.text();
    let d = {};
    try {
      d = JSON.parse(raw);
    } catch {
      throw new Error(`bad JSON (${r.status})`);
    }
    if (!r.ok) {
      throw new Error(pickApiError(d) || `HTTP ${r.status}`);
    }
    taskTypesCache = Array.isArray(d.task_types) ? d.task_types : [];
  } catch (e) {
    taskTypesCache = [];
    if (err) err.textContent = `${t("taskTypesLoadFailed")} ${e && e.message ? e.message : ""}`.trim();
  }
  const selRun = document.getElementById("f_task_type");
  if (selRun) {
    selRun.innerHTML = "";
    const rows = [...taskTypesCache];
    rows.forEach((tmeta) => {
      if (!tmeta || !tmeta.id) return;
      const opt = document.createElement("option");
      opt.value = tmeta.id;
      const base = taskTypeDisplayName(tmeta);
      opt.textContent = tmeta.is_supported ? base : `${base} — ${t("taskTypeDisabledSuffix")}`;
      opt.disabled = !tmeta.is_supported;
      selRun.appendChild(opt);
    });
    const firstOk = rows.find((x) => x && x.is_supported);
    if (firstOk) selRun.value = firstOk.id;
    else if (rows.length) selRun.value = rows[0].id;
  }
  populateDataTaskTypeFilter();
  syncTaskMetaFromCache();
  syncRunAdvancedTempsUi();
  await refreshGuiConfigCache(selectedRunTaskType());
  syncSampleFullUi();
}

/** After language change: refresh labels without refetching /api/task-types */
function refreshRunTaskTypeSelectLabels() {
  const selRun = document.getElementById("f_task_type");
  if (selRun) {
    [...selRun.options].forEach((opt) => {
      const meta = taskTypesCache.find((x) => x && x.id === opt.value);
      if (!meta) return;
      const base = taskTypeDisplayName(meta);
      opt.textContent = meta.is_supported ? base : `${base} — ${t("taskTypeDisabledSuffix")}`;
    });
  }
  populateDataTaskTypeFilter();
  syncTaskMetaFromCache();
}

function syncTaskMetaFromCache() {
  const tt = selectedRunTaskType();
  const meta = taskTypesCache.find((x) => x && x.id === tt);
  const err = document.getElementById("taskTypeErr");
  if (!meta) return;
  if (err) {
    err.textContent = "";
    if (!meta.is_supported) err.textContent = taskDisabledBannerText(meta);
  }
}

function dataFilterTaskType() {
  const el = document.getElementById("f_data_task_type");
  return el && el.value ? el.value : "";
}

function populateDataTaskTypeFilter() {
  const selData = document.getElementById("f_data_task_type");
  if (!selData) return;
  const previous = selData.value;
  selData.innerHTML = "";
  const ph = document.createElement("option");
  ph.value = "";
  ph.disabled = true;
  ph.selected = true;
  ph.textContent = t("dataTaskFilterPlaceholder");
  selData.appendChild(ph);
  const rows = [...taskTypesCache];
  rows.forEach((tmeta) => {
    if (!tmeta || !tmeta.id) return;
    const opt = document.createElement("option");
    opt.value = tmeta.id;
    opt.textContent = taskTypeDisplayName(tmeta);
    selData.appendChild(opt);
  });
  if (previous && [...selData.options].some((o) => o.value === previous && !o.disabled)) {
    selData.value = previous;
  }
}

function getLs(k, d) {
  try {
    const v = localStorage.getItem(k);
    return v != null ? v : d;
  } catch {
    return d;
  }
}
function setLs(k, v) {
  try {
    localStorage.setItem(k, v);
  } catch { /* empty */ }
}

function applyTheme() {
  const a = getLs("appearance", "system");
  const root = document.documentElement;
  if (a === "dark") {
    root.setAttribute("data-theme", "dark");
  } else if (a === "light") {
    root.removeAttribute("data-theme");
  } else {
    const d = window.matchMedia("(prefers-color-scheme: dark)").matches;
    if (d) root.setAttribute("data-theme", "dark");
    else root.removeAttribute("data-theme");
  }
}

function loadFormFromStorage() {
  const sa = document.getElementById("set_appearance");
  const sl = document.getElementById("set_lang");
  if (sa) sa.value = getLs("appearance", "system");
  if (sl) sl.value = getLs("lang", "en");
  document.documentElement.lang = getLs("lang", "en") === "zh" ? "zh-CN" : "en";
}

/* Navigation */
document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const p = btn.getAttribute("data-panel");
    document.querySelectorAll(".panel").forEach((x) => x.classList.remove("active"));
    const panel = document.getElementById(`panel-${p}`);
    if (panel) panel.classList.add("active");
    if (p === "rewrite") {
      refreshGuiConfigCache(selectedRunTaskType())
        .then(() => updateRewriteApiConfigStatus())
        .catch(() => {});
    }
    if (p === "data" && typeof dataSplitReclamp === "function") {
      requestAnimationFrame(() => dataSplitReclamp());
    }
  });
});

/* Defaults + presets */
const NEW_CUSTOM = "__new_custom__";
const BUILTIN_LEVELS = ["low", "medium", "high"];

let unclearPresets = null;

function resetFallibleCustomForm() {
  ["f_custom_preset_name", "f_ptrig", "f_ws", "f_wsp", "f_wr"].forEach((id) => {
    const n = document.getElementById(id);
    if (n) n.value = "";
  });
}

function openFallibleCustomModal() {
  const modal = document.getElementById("modalFallibleCustom");
  if (!modal) return;
  const errModal = document.getElementById("fallibleModalErr");
  if (errModal) errModal.textContent = "";
  flashModalSaveFeedback(document.getElementById("fallibleCustomSaveFeedback"), "", 0);
  resetFallibleCustomForm();
  try {
    applyI18n(modal);
  } catch (e) {
    console.warn("applyI18n fallible modal", e);
  }
  modal.classList.add("open");
  modal.setAttribute("aria-hidden", "false");
}

function closeFallibleCustomModal() {
  const modal = document.getElementById("modalFallibleCustom");
  if (!modal) return;
  modal.classList.remove("open");
  modal.setAttribute("aria-hidden", "true");
}

function presetNameReserved(name) {
  const n = (name || "").trim();
  if (!n) return false;
  if (n === NEW_CUSTOM) return true;
  return BUILTIN_LEVELS.includes(n.toLowerCase());
}

async function loadDefaults() {
  try {
    const r = await fetch(`${API}/api/defaults`);
    const raw = await r.text();
    let d = {};
    try {
      d = JSON.parse(raw);
    } catch {
      throw new Error(`bad JSON (${r.status})`);
    }
    if (!r.ok) throw new Error(pickApiError(d) || `HTTP ${r.status}`);
    unclearPresets = d.unclear_presets;
    runDefaultExp = d.exp || "dfs_init_ctx_gate";
    const seedS = document.getElementById("f_seed_sampling");
    const seedF = document.getElementById("f_seed_fallible");
    const defS = d.seed != null ? String(d.seed) : String(DEFAULT_SEED);
    const defF = d.fallible_seed != null ? String(d.fallible_seed) : defS;
    if (seedS && (seedS.value == null || String(seedS.value).trim() === "")) {
      seedS.value = defS;
    }
    if (seedF && (seedF.value == null || String(seedF.value).trim() === "")) {
      seedF.value = defF;
    }
    const want = d.unclear_error_level && BUILTIN_LEVELS.includes(d.unclear_error_level)
      ? d.unclear_error_level
      : "medium";
    rebuildUnclearLevelOptions(want);
  } catch (e) {
    console.warn("loadDefaults failed", e);
    unclearPresets = unclearPresets || null;
    rebuildUnclearLevelOptions("medium");
  }
  syncFallibleCustomUi();
}

function getCustomPresets() {
  try {
    const a = JSON.parse(getLs(LS_FALLIBLE_PRESETS, "[]"));
    return Array.isArray(a) ? a : [];
  } catch {
    return [];
  }
}

function setCustomPresets(list) {
  setLs(LS_FALLIBLE_PRESETS, JSON.stringify(list));
}

function rebuildUnclearLevelOptions(selectValue) {
  const sel = document.getElementById("f_unclear_lvl");
  if (!sel) return;
  const prev = selectValue != null ? selectValue : sel.value;
  sel.innerHTML = "";
  BUILTIN_LEVELS.forEach((v) => {
    const o = document.createElement("option");
    o.value = v;
    o.textContent = v;
    sel.appendChild(o);
  });
  getCustomPresets().forEach((p) => {
    if (!p || !p.name) return;
    const o = document.createElement("option");
    o.value = p.name;
    o.textContent = p.name;
    sel.appendChild(o);
  });

  const pick = prev && [...sel.options].some((x) => x.value === prev) ? prev : "medium";
  sel.value = pick;
  sel.dataset._prevValue = pick;
}

function syncFallibleCustomUi() {
  const sel = document.getElementById("f_unclear_lvl");
  const delRow = document.getElementById("fallibleDeleteRow");
  if (!sel) return;
  const v = sel.value;
  const isSaved = getCustomPresets().some((p) => p && p.name === v);
  if (delRow) delRow.classList.toggle("hidden", !isSaved);
}

function onUnclearLevelChange() {
  syncFallibleCustomUi();
}

document.getElementById("f_unclear_lvl")?.addEventListener("change", (ev) => {
  const sel = ev.target;
  sel.dataset._prevValue = sel.value;
  onUnclearLevelChange();
});

document.getElementById("btnOpenFallibleCustom")?.addEventListener("click", () => {
  openFallibleCustomModal();
});

document.getElementById("btnSaveCustomPreset")?.addEventListener("click", () => {
  const errEl = document.getElementById("fallibleModalErr");
  if (errEl) errEl.textContent = "";
  const a = parseFloat(document.getElementById("f_ws").value);
  const b = parseFloat(document.getElementById("f_wsp").value);
  const c = parseFloat(document.getElementById("f_wr").value);
  if (Number.isNaN(a) || Number.isNaN(b) || Number.isNaN(c) || Math.abs(a + b + c - 1) > WEIGHT_SUM_EPS) {
    if (errEl) errEl.textContent = t("weightSumError");
    return;
  }
  const nameIn = (document.getElementById("f_custom_preset_name").value || "").trim();
  const name = nameIn || t("customPresetUnnamed");
  if (presetNameReserved(name)) {
    if (errEl) errEl.textContent = t("presetNameReserved");
    return;
  }
  const p = (document.getElementById("f_ptrig").value || "").trim();
  let p_trigger = null;
  if (p) {
    const pv = parseFloat(p);
    if (Number.isNaN(pv) || pv < 0 || pv > 1) {
      if (errEl) errEl.textContent = t("pTriggerRange");
      return;
    }
    p_trigger = pv;
  }
  const rec = { name, p_trigger, w_slot: a, w_spec: b, w_ref: c };
  const list = getCustomPresets().filter((x) => !x || x.name !== name);
  list.push(rec);
  setCustomPresets(list);
  rebuildUnclearLevelOptions(name);
  syncFallibleCustomUi();
  const fb = document.getElementById("fallibleCustomSaveFeedback");
  flashModalSaveFeedback(fb, t("saveFeedbackOk"), MODAL_FEEDBACK_MS);
  setTimeout(() => {
    closeFallibleCustomModal();
    if (fb) flashModalSaveFeedback(fb, "", 0);
  }, 500);
});

document.getElementById("btnCancelCustomEdit")?.addEventListener("click", () => {
  const errEl = document.getElementById("fallibleModalErr");
  if (errEl) errEl.textContent = "";
  closeFallibleCustomModal();
});

document.getElementById("btnFallibleCustomCloseX")?.addEventListener("click", () => {
  const errEl = document.getElementById("fallibleModalErr");
  if (errEl) errEl.textContent = "";
  closeFallibleCustomModal();
});

document.getElementById("btnDeleteCustomPreset")?.addEventListener("click", () => {
  const sel = document.getElementById("f_unclear_lvl");
  const name = sel && sel.value;
  if (!name || name === NEW_CUSTOM || BUILTIN_LEVELS.includes(name)) return;
  setCustomPresets(getCustomPresets().filter((x) => !x || x.name !== name));
  rebuildUnclearLevelOptions("medium");
  syncFallibleCustomUi();
  const n = document.getElementById("f_custom_preset_name");
  if (n) n.value = "";
});

function sampleInputMeansFull(raw) {
  const s = (raw || "").trim();
  if (!s) return false;
  if (s.toUpperCase() === "ALL") return true;
  const token = (t("sampleInputAllValue") || "").trim();
  return token !== "" && (s === token || s.toUpperCase() === token.toUpperCase());
}

function syncSampleFullUi() {
  const cb = document.getElementById("f_sample_full");
  const n = document.getElementById("f_sample_n");
  if (!n) return;
  const full = !!cb?.checked;
  if (full) {
    n.value = t("sampleInputAllValue");
    n.readOnly = true;
  } else {
    n.readOnly = false;
  }
}

function applySamplePresetButton(btn) {
  if (!btn) return;
  const preset = btn.getAttribute("data-sample-preset");
  const cb = document.getElementById("f_sample_full");
  const n = document.getElementById("f_sample_n");
  if (!cb || !n || !preset) return;
  if (preset === "full") {
    cb.checked = true;
  } else {
    cb.checked = false;
    const v = parseInt(preset, 10);
    if (Number.isFinite(v) && v >= 1) n.value = String(v);
  }
  syncSampleFullUi();
}

/** Direct button listeners (delegation on outer modal can miss target / hit overlaid nodes). */
function bindSamplePresetButtons() {
  const modal = document.getElementById("modalAdvancedRun");
  if (!modal) return;
  modal.querySelectorAll("[data-sample-preset]").forEach((btn) => {
    if (btn.dataset.samplePresetBound === "1") return;
    btn.dataset.samplePresetBound = "1";
    btn.addEventListener("click", (ev) => {
      ev.preventDefault();
      applySamplePresetButton(btn);
    });
  });
}

document.getElementById("f_sample_n")?.addEventListener("input", () => {
  const cb = document.getElementById("f_sample_full");
  const n = document.getElementById("f_sample_n");
  if (!cb || !n || n.readOnly) return;
  if (sampleInputMeansFull(n.value)) {
    cb.checked = true;
    syncSampleFullUi();
    return;
  }
  if (cb.checked) cb.checked = false;
  syncSampleFullUi();
});

function getRunModeAndSample() {
  const raw = (document.getElementById("f_sample_n")?.value || "").trim();
  if (document.getElementById("f_sample_full")?.checked || sampleInputMeansFull(raw)) {
    return { mode: "full", sample_n: null };
  }
  const n = parseInt(raw, 10);
  if (!Number.isFinite(n) || n < 1) return { error: t("sampleCustomInvalid") };
  return { mode: "sample", sample_n: n };
}

function parseMaxSteps() {
  const raw = (document.getElementById("f_maxsteps")?.value ?? "").toString().trim();
  if (raw === "") return { ok: true, value: 20 };
  const n = parseInt(raw, 10);
  if (Number.isNaN(n)) return { ok: false };
  return { ok: true, value: n };
}

/* Datasets */
function syncDeleteDatasetButton() {
  const sel = document.getElementById("f_dataset");
  const btn = document.getElementById("btnDeleteDataset");
  if (!btn || !sel) return;
  btn.disabled = !sel.options.length || !sel.value;
}

async function deleteDatasetFile(path) {
  const errEl = document.getElementById("datasetErr");
  if (errEl) errEl.textContent = "";
  const tt = selectedRunTaskType();
  let r;
  let j;
  try {
    r = await fetch(`${API}/api/datasets/delete`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path, task_type: tt }),
    });
    j = await r.json();
  } catch (e) {
    if (errEl) errEl.textContent = t("runNetworkError");
    return;
  }
  if (!r.ok || !j.ok) {
    if (errEl) errEl.textContent = pickApiError(j) || t("datasetDeleteFailed");
    return;
  }
  const sel = document.getElementById("f_dataset");
  const reselect = sel && sel.value === path ? "" : sel ? sel.value : "";
  await loadDatasets(reselect);
}

async function loadDatasets(selectPath) {
  const sel = document.getElementById("f_dataset");
  const errEl = document.getElementById("datasetErr");
  if (!sel) return;
  let keep;
  if (selectPath !== undefined && selectPath !== null) {
    keep = selectPath;
  } else {
    keep = sel.value;
  }
  sel.innerHTML = "";
  if (errEl) errEl.textContent = "";
  const tt = selectedRunTaskType();
  const url = `${API}/api/datasets${tt ? `?task_type=${encodeURIComponent(tt)}` : ""}`;
  try {
    const r = await fetch(url);
    const raw = await r.text();
    let d = {};
    try {
      d = JSON.parse(raw);
    } catch {
      throw new Error(`bad JSON (${r.status})`);
    }
    if (!r.ok) throw new Error(pickApiError(d) || `HTTP ${r.status}`);
    const datasets = d.datasets || [];
    if (keep && !datasets.some((x) => x.path === keep)) keep = "";
    datasets.forEach((x) => {
      const o = document.createElement("option");
      o.value = x.path;
      o.textContent = x.label || x.name;
      sel.appendChild(o);
    });
    if (keep && [...sel.options].some((o) => o.value === keep)) {
      sel.value = keep;
    } else if (sel.options.length) {
      sel.selectedIndex = 0;
    }
    syncDeleteDatasetButton();
  } catch (e) {
    if (errEl) errEl.textContent = `${t("datasetLoadFailed")} ${e && e.message ? e.message : ""}`.trim();
    syncDeleteDatasetButton();
  }
}

document.getElementById("f_dataset")?.addEventListener("change", syncDeleteDatasetButton);

document.getElementById("btnDeleteDataset")?.addEventListener("click", () => {
  const sel = document.getElementById("f_dataset");
  if (!sel || !sel.value) return;
  datasetDeletePendingPath = sel.value;
  const modal = document.getElementById("modalDatasetDelete");
  if (modal) {
    try {
      applyI18n(modal);
    } catch (e) {
      console.warn("applyI18n dataset delete modal", e);
    }
    modal.classList.add("open");
    modal.setAttribute("aria-hidden", "false");
    document.getElementById("btnDatasetDeleteConfirm")?.focus();
  }
});

function closeDatasetDeleteModal() {
  const modal = document.getElementById("modalDatasetDelete");
  datasetDeletePendingPath = null;
  if (modal) {
    modal.classList.remove("open");
    modal.setAttribute("aria-hidden", "true");
  }
}

document.getElementById("btnDatasetDeleteConfirm")?.addEventListener("click", async () => {
  const path = datasetDeletePendingPath;
  closeDatasetDeleteModal();
  if (path) await deleteDatasetFile(path);
});

document.getElementById("btnDatasetDeleteCancel")?.addEventListener("click", closeDatasetDeleteModal);
document.getElementById("btnDatasetDeleteCloseX")?.addEventListener("click", closeDatasetDeleteModal);

document.getElementById("modalDatasetDelete")?.addEventListener("click", (e) => {
  if (e.target?.id === "modalDatasetDelete") closeDatasetDeleteModal();
});

document.addEventListener("keydown", (ev) => {
  if (ev.key !== "Escape") return;
  const m = document.getElementById("modalDatasetDelete");
  if (m && m.classList.contains("open")) {
    ev.preventDefault();
    closeDatasetDeleteModal();
  }
});

function syncDatasetFilePickDisplay() {
  const inp = document.getElementById("f_dataset_file");
  const nameEl = document.getElementById("datasetFilePickedName");
  if (!nameEl) return;
  if (inp && inp.files && inp.files[0]) {
    nameEl.textContent = inp.files[0].name;
  } else {
    nameEl.textContent = t("noDatasetFilePicked");
  }
}

document.getElementById("btnPickDatasetFile")?.addEventListener("click", () => {
  document.getElementById("f_dataset_file")?.click();
});

document.getElementById("f_dataset_file")?.addEventListener("change", () => {
  syncDatasetFilePickDisplay();
});

document.getElementById("btnUploadDataset")?.addEventListener("click", async () => {
  const inp = document.getElementById("f_dataset_file");
  const errEl = document.getElementById("datasetErr");
  if (errEl) errEl.textContent = "";
  if (!inp || !inp.files || !inp.files[0]) {
    if (errEl) errEl.textContent = t("uploadFail");
    return;
  }
  const fd = new FormData();
  fd.append("file", inp.files[0]);
  fd.append("task_type", selectedRunTaskType());
  let r;
  let j;
  try {
    r = await fetch(`${API}/api/datasets/upload`, { method: "POST", body: fd });
    j = await r.json();
  } catch (e) {
    if (errEl) errEl.textContent = t("runNetworkError");
    return;
  }
  if (!r.ok || !j.ok) {
    if (errEl) errEl.textContent = pickApiError(j) || t("uploadFail");
    return;
  }
  inp.value = "";
  syncDatasetFilePickDisplay();
  await loadDatasets(j.dataset.path);
});

document.getElementById("f_task_type")?.addEventListener("change", async () => {
  syncTaskMetaFromCache();
  syncRunAdvancedTempsUi();
  await refreshGuiConfigCache(selectedRunTaskType());
  const adv = document.getElementById("modalAdvancedRun");
  if (adv && adv.classList.contains("open")) {
    await loadGuiConfigIntoAdvancedModal();
  }
  const apiM = document.getElementById("modalApiConfig");
  if (apiM && apiM.classList.contains("open")) {
    await loadGuiConfigIntoApiModal();
  }
  const rewriteM = document.getElementById("modalRewriteApiConfig");
  if (rewriteM && rewriteM.classList.contains("open")) {
    await loadGuiConfigIntoRewriteApiModal();
  }
  await loadDatasets();
});

const modalAdvancedRun = document.getElementById("modalAdvancedRun");
const modalApiConfig = document.getElementById("modalApiConfig");

document.getElementById("btnOpenAdvancedRun")?.addEventListener("click", async () => {
  flashModalSaveFeedback(document.getElementById("advSaveFeedback"), "", 0);
  await loadGuiConfigIntoAdvancedModal();
  if (modalAdvancedRun) {
    modalAdvancedRun.classList.add("open");
    modalAdvancedRun.setAttribute("aria-hidden", "false");
  }
});

document.getElementById("btnOpenApiConfig")?.addEventListener("click", async () => {
  flashModalSaveFeedback(document.getElementById("apiSaveFeedback"), "", 0);
  await loadGuiConfigIntoApiModal();
  if (modalApiConfig) {
    modalApiConfig.classList.add("open");
    modalApiConfig.setAttribute("aria-hidden", "false");
  }
});

function closeAdvancedRunModal() {
  if (modalAdvancedRun) {
    modalAdvancedRun.classList.remove("open");
    modalAdvancedRun.setAttribute("aria-hidden", "true");
  }
}

function closeApiConfigModal() {
  if (modalApiConfig) {
    modalApiConfig.classList.remove("open");
    modalApiConfig.setAttribute("aria-hidden", "true");
  }
  updateApiConfigStatus();
}

document.getElementById("btnAdvClose")?.addEventListener("click", closeAdvancedRunModal);
document.getElementById("btnAdvCloseX")?.addEventListener("click", closeAdvancedRunModal);
document.getElementById("btnApiClose")?.addEventListener("click", closeApiConfigModal);
document.getElementById("btnApiCloseX")?.addEventListener("click", closeApiConfigModal);

const modalRewriteApiConfig = document.getElementById("modalRewriteApiConfig");

document.getElementById("btnOpenRewriteApiConfig")?.addEventListener("click", async () => {
  flashModalSaveFeedback(document.getElementById("rewriteApiSaveFeedback"), "", 0);
  await loadGuiConfigIntoRewriteApiModal();
  if (modalRewriteApiConfig) {
    modalRewriteApiConfig.classList.add("open");
    modalRewriteApiConfig.setAttribute("aria-hidden", "false");
  }
});

function closeRewriteApiModal() {
  if (modalRewriteApiConfig) {
    modalRewriteApiConfig.classList.remove("open");
    modalRewriteApiConfig.setAttribute("aria-hidden", "true");
  }
  updateRewriteApiConfigStatus();
}

document.getElementById("btnRewriteApiClose")?.addEventListener("click", closeRewriteApiModal);
document.getElementById("btnRewriteApiCloseX")?.addEventListener("click", closeRewriteApiModal);

document.getElementById("btnRewriteApiSave")?.addEventListener("click", () => {
  saveRewriteApiToStorage(readRewriteConfigFromForm());
  flashModalSaveFeedback(document.getElementById("rewriteApiSaveFeedback"), t("rewriteSaveFeedbackOk"));
  updateRewriteApiConfigStatus();
});

document.getElementById("btnRwTestApi")?.addEventListener("click", async () => {
  const out = document.getElementById("testApiResultRw");
  if (out) out.textContent = t("testing");
  const k = document.getElementById("rw_cfg_api_key");
  const u = document.getElementById("rw_cfg_base_url");
  const m = document.getElementById("rw_cfg_model");
  const body = {
    api_key: k ? k.value : "",
    base_url: u ? u.value : "",
    model: m ? m.value : "",
  };
  let r;
  let j;
  try {
    r = await fetch(`${API}/api/test-api`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    j = await r.json();
  } catch (e) {
    if (out) out.textContent = t("runNetworkError");
    return;
  }
  if (out) out.textContent = j.ok ? `${j.message}: ${(j.response || "").slice(0, 60)}` : (pickApiError(j) || "fail");
});

document.getElementById("modalRewriteApiConfig")?.addEventListener("input", () => {
  if (document.getElementById("modalRewriteApiConfig")?.classList.contains("open")) {
    updateRewriteApiConfigStatus();
  }
});

document.getElementById("btnAdvSaveDisk")?.addEventListener("click", async () => {
  const tt = selectedRunTaskType();
  const errEl = document.getElementById("taskTypeErr");
  try {
    const r = await fetch(`${API}/api/gui-config/run/${encodeURIComponent(tt)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        credentials: readCredentialsMergedForSave(),
        advanced: readAdvancedJsonFromForm(),
      }),
    });
    const j = await r.json();
    if (!r.ok || !j.ok) {
      if (errEl) errEl.textContent = pickApiError(j) || "save failed";
      return;
    }
    await refreshGuiConfigCache(tt);
    if (errEl) errEl.textContent = "";
    flashModalSaveFeedback(document.getElementById("advSaveFeedback"), t("saveFeedbackOk"));
  } catch (e) {
    if (errEl) errEl.textContent = t("runNetworkError");
  }
});

document.getElementById("btnApiSaveDisk")?.addEventListener("click", async () => {
  const tt = selectedRunTaskType();
  const errEl = document.getElementById("taskTypeErr");
  try {
    const r = await fetch(`${API}/api/gui-config/run/${encodeURIComponent(tt)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        credentials: readCredentialsMergedForSave(),
        advanced: readAdvancedJsonFromForm(),
      }),
    });
    const j = await r.json();
    if (!r.ok || !j.ok) {
      if (errEl) errEl.textContent = pickApiError(j) || "save failed";
      return;
    }
    await refreshGuiConfigCache(tt);
    if (errEl) errEl.textContent = "";
    flashModalSaveFeedback(document.getElementById("apiSaveFeedback"), t("saveFeedbackOk"));
  } catch (e) {
    if (errEl) errEl.textContent = t("runNetworkError");
  }
});

document.getElementById("modalApiConfig")?.addEventListener("input", () => {
  if (document.getElementById("modalApiConfig")?.classList.contains("open")) {
    updateApiConfigStatus();
  }
});
document.getElementById("advCredMount")?.addEventListener("click", async (e) => {
  const btn = e.target && e.target.closest ? e.target.closest("[data-test-api-role]") : null;
  if (!btn) return;
  const role = btn.getAttribute("data-test-api-role");
  if (!role) return;
  const out = document.getElementById(`testApiResultAdv_${role}`);
  if (!out) return;
  out.textContent = t("testing");
  const k = document.getElementById(`adv_key_${role}`);
  const u = document.getElementById(`adv_url_${role}`);
  const m = document.getElementById(`adv_model_${role}`);
  const body = {
    api_key: k ? k.value : "",
    base_url: u ? u.value : "",
    model: m ? m.value : "",
  };
  const r = await fetch(`${API}/api/test-api`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const j = await r.json();
  out.textContent = j.ok ? `${j.message}: ${(j.response || "").slice(0, 60)}` : (pickApiError(j) || "fail");
});

/* Run job */
let runTimer = null;

function setRunJobUiIdle() {
  activeRunJobId = null;
  const start = document.getElementById("btnStartRun");
  const stop = document.getElementById("btnStopRun");
  if (start) start.disabled = false;
  if (stop) stop.disabled = true;
}

function setRunJobUiActive(jid) {
  activeRunJobId = jid;
  const start = document.getElementById("btnStartRun");
  const stop = document.getElementById("btnStopRun");
  if (start) start.disabled = true;
  if (stop) stop.disabled = false;
}

function parseSeedValue() {
  const raw = (document.getElementById("f_seed_sampling")?.value) || "";
  const s = String(raw).trim();
  if (s === "") return DEFAULT_SEED;
  const n = parseInt(s, 10);
  return Number.isNaN(n) ? DEFAULT_SEED : n;
}

function parseFallibleSeedValue() {
  const raw = (document.getElementById("f_seed_fallible")?.value) || "";
  const s = String(raw).trim();
  if (s === "") return DEFAULT_SEED;
  const n = parseInt(s, 10);
  return Number.isNaN(n) ? DEFAULT_SEED : n;
}

function credentialsForRun() {
  const tt = selectedRunTaskType();
  const roles = getSettingsModelRolesForTaskType(tt);
  const fromDom = readCredentialsFromAdvForm();
  const cached = guiConfigCache[tt]?.credentials || {};
  const out = {};
  roles.forEach((r) => {
    const d = fromDom[r] || {};
    const c = cached[r] || {};
    out[r] = {
      api_key: (d.api_key || "").trim() || (c.api_key || "").trim(),
      base_url: (d.base_url || "").trim() || (c.base_url || "").trim(),
      model: (d.model || "").trim() || (c.model || "").trim(),
    };
  });
  return out;
}

document.getElementById("btnStartRun")?.addEventListener("click", async () => {
  await refreshGuiConfigCache(selectedRunTaskType());
  const errEl = document.getElementById("fallibleErr");
  if (errEl) errEl.textContent = "";
  const st = document.getElementById("runJobStatus");
  const bStart = document.getElementById("btnStartRun");
  if (bStart) bStart.disabled = true;
  if (st) st.textContent = t("starting");

  const lvl = document.getElementById("f_unclear_lvl")?.value || "medium";

  let unclearErrorLevel = "medium";
  let unclearWeights = null;
  let unclearPtr = null;
  let unclearCustomPresetName = null;

  if (BUILTIN_LEVELS.includes(lvl)) {
    unclearErrorLevel = lvl;
  } else {
    const preset = getCustomPresets().find((x) => x && x.name === lvl);
    if (!preset) {
      if (errEl) errEl.textContent = t("presetNotFound");
      setRunJobUiIdle();
      if (st) st.textContent = "—";
      return;
    }
    unclearErrorLevel = "medium";
    unclearWeights = [preset.w_slot, preset.w_spec, preset.w_ref];
    if (preset.p_trigger != null) unclearPtr = preset.p_trigger;
    unclearCustomPresetName = preset.name;
  }

  const ms = parseMaxSteps();
  if (!ms.ok) {
    if (errEl) errEl.textContent = t("maxStepsInvalid");
    setRunJobUiIdle();
    if (st) st.textContent = "—";
    return;
  }

  const modeSample = getRunModeAndSample();
  if (modeSample.error) {
    if (errEl) errEl.textContent = modeSample.error;
    setRunJobUiIdle();
    if (st) st.textContent = "—";
    return;
  }

  const maxTokRaw = (document.getElementById("f_maxtok").value || "").trim();
  let maxTokens = 1024;
  if (maxTokRaw !== "") {
    maxTokens = parseInt(maxTokRaw, 10);
    if (Number.isNaN(maxTokens)) {
      if (errEl) errEl.textContent = "max_tokens invalid";
      setRunJobUiIdle();
      if (st) st.textContent = "—";
      return;
    }
  }

  const toRaw = (document.getElementById("f_timeout").value || "").trim();
  let timeoutSec = 120;
  if (toRaw !== "") {
    const tf = parseFloat(toRaw);
    if (Number.isNaN(tf)) {
      if (errEl) errEl.textContent = "timeout invalid";
      setRunJobUiIdle();
      if (st) st.textContent = "—";
      return;
    }
    timeoutSec = tf;
  }

  const body = {
    task_type: selectedRunTaskType(),
    credentials: credentialsForRun(),
    mode: modeSample.mode,
    exp: runDefaultExp,
    data_path: document.getElementById("f_dataset").value,
    sample_n: modeSample.sample_n,
    max_steps: ms.value,
    temperature: parseFloat(document.getElementById("f_temp").value),
    judge_temperature: parseFloat(document.getElementById("f_jtemp").value),
    user_temperature: parseFloat(document.getElementById("f_utemp").value),
    max_tokens: maxTokens,
    timeout: timeoutSec,
    seed: parseSeedValue(),
    fallible_seed: parseFallibleSeedValue(),
    verbose: true,
    unclear_injection_enabled: document.getElementById("f_unclear_on").checked,
    unclear_error_level: unclearErrorLevel,
    unclear_p_trigger: unclearPtr,
    unclear_weights: unclearWeights,
  };
  const advRun = readAdvancedJsonFromForm();
  if ((selectedRunTaskType() || "") === "code_requirement_clarification__clarifygpt") {
    body.clarifygpt_inference_type = advRun.clarifygpt_inference_type;
    body.regenerate_askcq = advRun.regenerate_askcq;
    body.oracle_from_llm = advRun.oracle_from_llm;
    body.no_synthesize = advRun.no_synthesize;
    body.mbpp_source_jsonl = advRun.mbpp_source_jsonl;
    body.mbpp_predict_jsonl = advRun.mbpp_predict_jsonl;
    body.exec_timeout = advRun.exec_timeout;
    body.interviewer_temperature = advRun.interviewer_temperature;
    body.interviewer_max_tokens = advRun.interviewer_max_tokens;
  }
  if ((selectedRunTaskType() || "") === "code_clarification__codeclarqa") {
    body.codeclarqa_codegen_eval = advRun.codeclarqa_codegen_eval;
    body.codeclarqa_predictions = advRun.codeclarqa_predictions;
  }
  if (unclearCustomPresetName) body.unclear_custom_preset_name = unclearCustomPresetName;

  let r;
  let j;
  try {
    r = await fetch(`${API}/api/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    j = await r.json();
  } catch (e) {
    document.getElementById("runJobId").textContent = "—";
    if (st) st.textContent = t("runNetworkError");
    setRunJobUiIdle();
    return;
  }
  if (r.status >= 400) {
    document.getElementById("runJobId").textContent = "—";
    if (st) st.textContent = pickApiError(j) || String(r.status);
    setRunJobUiIdle();
    return;
  }
  const jid = j.job_id;
  document.getElementById("runJobId").textContent = jid;
  if (st) st.textContent = "pending";
  setRunJobUiActive(jid);
  if (runTimer) clearInterval(runTimer);
  runTimer = setInterval(() => pollJob(jid), 1000);
  pollJob(jid);
});

document.getElementById("btnStopRun")?.addEventListener("click", async () => {
  if (!activeRunJobId) return;
  try {
    const r = await fetch(`${API}/api/run/${activeRunJobId}/stop`, { method: "POST" });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) {
      const stStop = document.getElementById("runJobStatus");
      if (stStop) stStop.textContent = pickApiError(j) || t("stopFailed");
    }
  } catch (e) {
    const stStop = document.getElementById("runJobStatus");
    if (stStop) stStop.textContent = t("runNetworkError");
  }
  pollJob(activeRunJobId);
});

async function pollJob(jid) {
  let s;
  let l;
  try {
    [s, l] = await Promise.all([
      fetch(`${API}/api/run/${jid}`).then((x) => x.json()),
      fetch(`${API}/api/run/${jid}/logs`).then((x) => x.json()),
    ]);
  } catch (e) {
    const stPoll = document.getElementById("runJobStatus");
    if (stPoll) stPoll.textContent = t("runNetworkError");
    return;
  }
  document.getElementById("runJobStatus").textContent = s.status;
  document.getElementById("runLogs").textContent = l.logs || "";
  const done = s.status === "completed" || s.status === "failed" || s.status === "cancelled";
  if (done) {
    if (runTimer) {
      clearInterval(runTimer);
      runTimer = null;
    }
    setRunJobUiIdle();
    if (s.status === "completed" && s.metrics_path) {
      document.querySelectorAll(".panel").forEach((x) => x.classList.remove("active"));
      const panelData = document.getElementById("panel-data");
      if (panelData) panelData.classList.add("active");
      document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
      const nb = document.querySelector('.nav-btn[data-panel="data"]');
      if (nb) nb.classList.add("active");
      (async () => {
        if (s.metrics_path) {
          try {
            const rm = await fetch(`${API}/api/metrics?path=${encodeURIComponent(s.metrics_path)}`).then((x) => x.json());
            const tt = rm.summary && rm.summary.task_type;
            const f = document.getElementById("f_data_task_type");
            if (f && tt) f.value = tt;
          } catch (e) {
            /* ignore */
          }
        }
        await loadDataResultsLists();
        const selM = document.getElementById("selMetrics");
        if (selM && s.metrics_path) {
          const has = [...selM.options].some((o) => o.value === s.metrics_path);
          if (has) selM.value = s.metrics_path;
          await loadMetricsByPath(s.metrics_path);
        } else {
          await loadMetricsByPath();
        }
        if (s.conversation_path) {
          const selC = document.getElementById("selConvFile");
          if (selC) {
            const hasC = [...selC.options].some((o) => o.value === s.conversation_path);
            if (hasC) selC.value = s.conversation_path;
            await loadConvByPath(selC.value || s.conversation_path);
          }
        }
        if (typeof dataSplitReclamp === "function") {
          requestAnimationFrame(() => dataSplitReclamp());
        }
      })();
    }
  }
}

function showDataResultsNeedTaskType() {
  const mb = document.getElementById("metricsBody");
  const cb = document.getElementById("convBody");
  if (mb) mb.innerHTML = "";
  syncMetricsShowFullUI(false);
  if (cb) cb.innerHTML = "";
  convData = { tasks: [], path: "" };
  const st = document.getElementById("selTask");
  if (st) st.innerHTML = "";
  syncConvShowFullUI();
}

const DATA_METRICS_PANE_LS = "fallible_tool_data_metrics_pane_px";

function initDataMetricsConvSplit() {
  const root = document.getElementById("dataSplitRoot");
  const divider = document.getElementById("dataMetricsConvDivider");
  const metricsBody = document.getElementById("metricsBody");
  if (!root || !divider || !metricsBody) return;

  const MIN_METRICS = 96;
  const MIN_CONV = 96;

  function metricsSplitLayoutReady() {
    const panel = document.getElementById("panel-data");
    const rect = root.getBoundingClientRect();
    return !!(panel && panel.classList.contains("active") && rect.height >= 120);
  }

  function clampMetricsHeight(px) {
    const rect = root.getBoundingClientRect();
    const avail = rect.height > 120 ? rect.height : Math.max(320, window.innerHeight * 0.5);
    const max = Math.max(MIN_METRICS + 8, avail - MIN_CONV - 12);
    return Math.min(Math.max(Math.round(px), MIN_METRICS), max);
  }

  /** Apply clamped height to CSS only (does not touch localStorage). */
  function applyMetricsHeight(px) {
    const h = clampMetricsHeight(px);
    root.style.setProperty("--data-metrics-pane-height", `${h}px`);
    return h;
  }

  function persistMetricsPaneHeight(h) {
    try {
      localStorage.setItem(DATA_METRICS_PANE_LS, String(h));
    } catch (e) {
      /* ignore */
    }
  }

  /** User-adjusted divider: clamp, apply, and persist. */
  function setMetricsHeight(px) {
    const h = applyMetricsHeight(px);
    persistMetricsPaneHeight(h);
  }

  function restoreOrDefault() {
    try {
      const raw = localStorage.getItem(DATA_METRICS_PANE_LS);
      if (raw != null) {
        const n = parseInt(raw, 10);
        if (!Number.isNaN(n)) {
          if (metricsSplitLayoutReady()) {
            applyMetricsHeight(n);
          } else {
            root.style.setProperty("--data-metrics-pane-height", `${n}px`);
          }
          return;
        }
      }
    } catch (e) {
      /* ignore */
    }
    root.style.removeProperty("--data-metrics-pane-height");
  }

  dataSplitReclamp = () => {
    try {
      if (!metricsSplitLayoutReady()) return;
      const raw = localStorage.getItem(DATA_METRICS_PANE_LS);
      if (raw == null) return;
      const n = parseInt(raw, 10);
      if (Number.isNaN(n)) return;
      const h = applyMetricsHeight(n);
      persistMetricsPaneHeight(h);
    } catch (e) {
      /* ignore */
    }
  };

  restoreOrDefault();
  requestAnimationFrame(() => {
    if (typeof dataSplitReclamp === "function") dataSplitReclamp();
  });

  let dragging = false;
  let startY = 0;
  let startH = 0;

  function onMove(e) {
    if (!dragging) return;
    const cy = e.clientY ?? e.touches?.[0]?.clientY ?? startY;
    setMetricsHeight(startH + (cy - startY));
    e.preventDefault();
  }

  function onUp() {
    dragging = false;
    document.removeEventListener("mousemove", onMove);
    document.removeEventListener("mouseup", onUp);
    document.removeEventListener("touchmove", onMove);
    document.removeEventListener("touchend", onUp);
    document.removeEventListener("touchcancel", onUp);
  }

  divider.addEventListener("mousedown", (e) => {
    e.preventDefault();
    dragging = true;
    startY = e.clientY;
    startH = metricsBody.getBoundingClientRect().height;
    document.addEventListener("mousemove", onMove);
    document.addEventListener("mouseup", onUp);
  });

  divider.addEventListener(
    "touchstart",
    (e) => {
      if (!e.touches.length) return;
      e.preventDefault();
      dragging = true;
      startY = e.touches[0].clientY;
      startH = metricsBody.getBoundingClientRect().height;
      document.addEventListener("touchmove", onMove, { passive: false });
      document.addEventListener("touchend", onUp);
      document.addEventListener("touchcancel", onUp);
    },
    { passive: false },
  );

  divider.addEventListener("dblclick", () => {
    try {
      localStorage.removeItem(DATA_METRICS_PANE_LS);
    } catch (e) {
      /* ignore */
    }
    root.style.removeProperty("--data-metrics-pane-height");
  });

  divider.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
    e.preventDefault();
    const cur = metricsBody.getBoundingClientRect().height;
    const step = e.shiftKey ? 48 : 12;
    setMetricsHeight(cur + (e.key === "ArrowDown" ? step : -step));
  });

  window.addEventListener("resize", () => {
    if (typeof dataSplitReclamp === "function") dataSplitReclamp();
  });
}

/* Metrics + conversations (single Results panel) */
async function loadDataResultsLists() {
  const tt = dataFilterTaskType();
  const sel = document.getElementById("selMetrics");
  const selc = document.getElementById("selConvFile");
  if (!tt) {
    if (sel) sel.innerHTML = "";
    if (selc) selc.innerHTML = "";
    const selT = document.getElementById("selTask");
    if (selT) selT.innerHTML = "";
    showDataResultsNeedTaskType();
    return;
  }
  const q = `?task_type=${encodeURIComponent(tt)}`;
  const r = await fetch(`${API}/api/results${q}`);
  const d = await r.json();

  if (sel) {
    sel.innerHTML = "";
    (d.metrics || []).forEach((x) => {
      const o = document.createElement("option");
      o.value = x.path;
      const tag = x.task_type ? ` · ${x.task_type}` : "";
      o.textContent = `${x.name}${tag}`;
      sel.appendChild(o);
    });
  }
  if (selc) {
    selc.innerHTML = "";
    (d.conversations || []).forEach((x) => {
      const o = document.createElement("option");
      o.value = x.path;
      const tag = x.task_type ? ` · ${x.task_type}` : "";
      o.textContent = `${x.name}${tag}`;
      selc.appendChild(o);
    });
  }
}

function formatMetricScalarForUi(v) {
  if (v === null || v === undefined) return "—";
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "number") {
    if (!Number.isFinite(v)) return String(v);
    if (Number.isInteger(v)) return String(v);
    const r = Math.round(v * 10000) / 10000;
    return String(r).replace(/\.?0+$/, "") || "0";
  }
  if (typeof v === "object") {
    try {
      return JSON.stringify(v);
    } catch (e) {
      return String(v);
    }
  }
  return String(v);
}

/** Omitted from main Metrics summary (ReqElicit-style chips). */
const METRICS_SUMMARY_OMIT_KEYS = new Set(["total_hidden_requirements", "total_elicited"]);

function omitMetricKeysForDisplay(obj) {
  const out = obj && typeof obj === "object" ? { ...obj } : {};
  METRICS_SUMMARY_OMIT_KEYS.forEach((k) => {
    delete out[k];
  });
  return out;
}

function pickQuantitativeEntries(obj) {
  const out = {};
  if (!obj || typeof obj !== "object") return out;
  Object.keys(obj).forEach((k) => {
    const v = obj[k];
    if (typeof v === "number" && Number.isFinite(v)) out[k] = v;
  });
  return out;
}

function pickQuantitativeFromCodeGenerationEvaluation(cge) {
  if (!cge || typeof cge !== "object") return {};
  const o = {};
  if (typeof cge.n_compared === "number" && Number.isFinite(cge.n_compared)) o.n_compared = cge.n_compared;
  if (typeof cge.codegen_errors === "number" && Number.isFinite(cge.codegen_errors) && cge.codegen_errors > 0) {
    o.codegen_errors = cge.codegen_errors;
  }
  const met = cge.metrics || {};
  Object.keys(met).forEach((k) => {
    const v = met[k];
    if (typeof v === "number" && Number.isFinite(v)) o[k] = v;
  });
  return o;
}

function pickQuantitativeFromClarifygptEvaluation(cge) {
  if (!cge || typeof cge !== "object") return {};
  const o = {};
  const es = cge.exec_summary || {};
  Object.keys(es).forEach((k) => {
    const v = es[k];
    if (typeof v === "number" && Number.isFinite(v)) o[k] = v;
  });
  return o;
}

function renderFallibleRewriteSummary(fr) {
  const f = fr || {};
  const rb = f.rewrite_back_count ?? 0;
  const counts = f.unclear_error_type_counts || {};
  const rows = {
    [t("metricsRewriteBackCount")]: rb,
    [t("wSlot")]: counts.slot_omission ?? 0,
    [t("wSpec")]: counts.specificity_reduction ?? 0,
    [t("wRef")]: counts.referential_ambiguity ?? 0,
  };
  return renderMetricsKvGrid(esc(t("metricsColFallible")), rows);
}

function renderMetricsTwoColumn(leftHtml, rightHtml) {
  return `<div class="metrics-two-col"><div class="metrics-two-col__eval">${leftHtml}</div>`
    + `<div class="metrics-two-col__fallible">${rightHtml}</div></div>`;
}

/** titleEscaped: already escaped HTML for inside <h3>. */
function renderMetricsKvGrid(titleEscaped, obj) {
  const entries = Object.entries(obj || {}).filter(([, val]) => val !== undefined && val !== null);
  if (!entries.length) return "";
  let h = `<h3 class="metrics-section-title">${titleEscaped}</h3><div class="metrics-metric-grid">`;
  entries.forEach(([k, val]) => {
    const disp = formatMetricScalarForUi(val);
    h += `<div class="metrics-metric-chip"><span class="metrics-metric-chip__key">${esc(String(k))}</span>`;
    h += `<span class="metrics-metric-chip__val">${esc(disp)}</span></div>`;
  });
  h += "</div>";
  return h;
}

function syncMetricsShowFullUI(hasExtra) {
  const wrap = document.getElementById("metricsShowFullWrap");
  const cb = document.getElementById("metricsShowFullCb");
  const extra = document.querySelector("#metricsBody .results-metrics-extra");
  if (!wrap || !cb) return;
  if (!hasExtra) {
    wrap.classList.add("hidden");
    cb.checked = false;
    if (extra) {
      extra.classList.add("hidden");
      extra.setAttribute("aria-hidden", "true");
    }
    return;
  }
  wrap.classList.remove("hidden");
  const on = cb.checked;
  if (extra) {
    extra.classList.toggle("hidden", !on);
    extra.setAttribute("aria-hidden", on ? "false" : "true");
  }
}

function initMetricsShowFullToggle() {
  const cb = document.getElementById("metricsShowFullCb");
  if (!cb || cb.dataset.bound === "1") return;
  cb.dataset.bound = "1";
  cb.addEventListener("change", () => {
    const extra = document.querySelector("#metricsBody .results-metrics-extra");
    if (!extra) return;
    const on = cb.checked;
    extra.classList.toggle("hidden", !on);
    extra.setAttribute("aria-hidden", on ? "false" : "true");
  });
}

function renderMetricsClarifyGPT(sm) {
  const el = document.getElementById("metricsBody");
  let extra = "";
  const cge = sm.clarifygpt_evaluation || {};
  let leftHtml = "";
  const cq = pickQuantitativeFromClarifygptEvaluation(cge);
  if (Object.keys(cq).length) {
    leftHtml += renderMetricsKvGrid(esc("clarifygpt_evaluation"), cq);
  }
  if (!leftHtml.trim()) {
    leftHtml = `<p class="panel-empty-msg">${esc(t("empty"))}</p>`;
  }
  const rightHtml = renderFallibleRewriteSummary(sm.fallible_rewrite_summary);
  const primary = renderMetricsTwoColumn(leftHtml, rightHtml);

  const ps = cge.per_sample_execution;
  if (Array.isArray(ps) && ps.length && ps.length <= 80) {
    extra += "<div class=\"table-wrap\"><table class=\"data\"><thead><tr>";
    ["task_id", "passed", "exec_result"].forEach((c) => { extra += `<th>${esc(c)}</th>`; });
    extra += "</tr></thead><tbody>";
    ps.forEach((row) => {
      if (!row || typeof row !== "object") return;
      const tid = row.task_id !== undefined ? row.task_id : "";
      const ok = row.passed !== undefined ? row.passed : "";
      const er = row.exec_result !== undefined ? String(row.exec_result).slice(0, 200) : "";
      extra += `<tr><td>${esc(String(tid))}</td><td>${esc(String(ok))}</td><td>${esc(er)}</td></tr>`;
    });
    extra += "</tbody></table></div>";
  }

  const tr = sm.task_results || [];
  extra += `<h3>${esc(t("clarMetricsPerTask"))}</h3>`;
  extra += "<div class=\"table-wrap\"><table class=\"data\"><thead><tr>";
  ["task_id", "injected", "rewrite_ok", "fallible_strict_hit", "mbpp_pass"].forEach((c) => { extra += `<th>${esc(c)}</th>`; });
  extra += "</tr></thead><tbody>";
  tr.forEach((row) => {
    const ev = row.evaluate || {};
    const trc = row.clarifygpt_trace || {};
    const inj = !!(row.unclear_injected ?? row.unclear_injected_turn);
    extra += `<tr><td>${esc(String(row.task_id || ""))}</td>`;
    extra += `<td>${inj}</td><td>${!!row.rewrite_ok}</td><td>${esc(String(ev.fallible_strict_hit))}</td>`;
    extra += `<td>${esc(String(trc.eval_passed ?? ""))}</td></tr>`;
  });
  extra += "</tbody></table></div>";

  extra += `<h3>${esc(t("clarMetricsPerTask"))} — ${esc(t("resultsExcerpts"))}</h3>`;
  extra += "<div class=\"table-wrap\"><table class=\"data\"><thead><tr>";
  ["task_id", "clar_cq_excerpt", "code_excerpt"].forEach((c) => { extra += `<th>${esc(c)}</th>`; });
  extra += "</tr></thead><tbody>";
  tr.forEach((row) => {
    const trc = row.clarifygpt_trace || {};
    const cqex = String(trc.clarifying_questions_block || "").slice(0, 120);
    const code = String(trc.raw_code_completion || "").slice(0, 100);
    extra += `<tr><td>${esc(String(row.task_id || ""))}</td><td>${esc(cqex)}</td><td>${esc(code)}</td></tr>`;
  });
  extra += "</tbody></table></div>";

  extra += `<h3>${esc(t("clarMetricsTraceFold"))}</h3>`;
  tr.forEach((row, idx) => {
    const trc = row.clarifygpt_trace || {};
    extra += `<details class="json-fold"><summary>${esc(String(row.task_id || idx))}</summary>`;
    extra += `<h4>${esc(t("clarPhaseAskcq"))}</h4><pre class="trace-pre">${esc(String(trc.askcq_raw || "")).slice(0, 24000)}</pre>`;
    extra += `<h4>${esc(t("clarAnswersOracleBlock"))}</h4><pre class="trace-pre">${esc(String(trc.oracle_answercq_raw || ""))}</pre>`;
    extra += `<h4>${esc(t("clarAnswersFallibleBlock"))}</h4><pre class="trace-pre">${esc(String(trc.fallible_answercq_raw || ""))}</pre>`;
    extra += `<h4>${esc(t("clarPhaseClarification"))}</h4><pre class="trace-pre">${esc(String(trc.clarification_block || ""))}</pre>`;
    extra += `<h4>${esc(t("clarPhaseRefined"))}</h4><pre class="trace-pre">${esc(String(trc.refined_requirement || ""))}</pre>`;
    extra += `<h4>${esc(t("clarPhaseCode"))}</h4><pre class="trace-pre">${esc(String(trc.raw_code_completion || ""))}</pre>`;
    extra += "</details>";
  });

  const extraTrim = extra.trim();
  el.innerHTML = `<div class="results-metrics-primary">${primary}</div>${extraTrim ? `<div class="results-metrics-extra hidden" aria-hidden="true">${extra}</div>` : ""}`;
  syncMetricsShowFullUI(!!extraTrim);
}

function renderMetricsCodeClarQA(sm) {
  const el = document.getElementById("metricsBody");
  let extra = "";
  const cge = sm.code_generation_evaluation || {};
  const leftQuant = {};
  Object.assign(leftQuant, pickQuantitativeFromCodeGenerationEvaluation(cge));
  let leftHtml = "";
  if (Object.keys(leftQuant).length) {
    leftHtml += renderMetricsKvGrid(esc(t("metricsColEvaluation")), leftQuant);
  }
  if (!leftHtml.trim()) {
    leftHtml = `<p class="panel-empty-msg">${esc(t("empty"))}</p>`;
  }
  const rightHtml = renderFallibleRewriteSummary(sm.fallible_rewrite_summary);
  const primary = renderMetricsTwoColumn(leftHtml, rightHtml);

  const tr = sm.task_results || [];
  extra += `<h3>clarQ_style_detail</h3>`;
  extra += "<div class=\"table-wrap\"><table class=\"data\"><thead><tr>";
  ["text", "type", "keyword", "question", "oracle_answer", "fallible_user_answer", "strict_hit"].forEach((c) => {
    extra += `<th>${esc(c)}</th>`;
  });
  extra += "</tr></thead><tbody>";
  tr.forEach((row) => {
    const it = row.item || {};
    const md = it.metadata || {};
    const ev = row.evaluate || {};
    const cells = [
      md.text || "",
      md.clarq_type || "",
      md.clarq_keyword || "",
      it.system_question || "",
      row.oracle_user_answer,
      row.fallible_user_answer,
      ev.fallible_strict_hit,
    ];
    extra += "<tr>";
    cells.forEach((cell) => {
      extra += `<td>${esc(String(cell ?? ""))}</td>`;
    });
    extra += "</tr>";
  });
  extra += "</tbody></table></div>";

  extra += `<h3>clarQ_style_detail — ${esc(t("resultsExcerpts"))}</h3>`;
  extra += "<div class=\"table-wrap\"><table class=\"data\"><thead><tr>";
  ["task_id", "reference_code"].forEach((c) => { extra += `<th>${esc(c)}</th>`; });
  extra += "</tr></thead><tbody>";
  tr.forEach((row) => {
    const it = row.item || {};
    const md = it.metadata || {};
    const refc = String(md.reference_code || "");
    extra += `<tr><td>${esc(String(row.task_id || ""))}</td><td>${esc(refc)}</td></tr>`;
  });
  extra += "</tbody></table></div>";

  const extraTrim = extra.trim();
  el.innerHTML = `<div class="results-metrics-primary">${primary}</div>${extraTrim ? `<div class="results-metrics-extra hidden" aria-hidden="true">${extra}</div>` : ""}`;
  syncMetricsShowFullUI(!!extraTrim);
}

function renderMetricsDefault(sm) {
  const el = document.getElementById("metricsBody");
  let hExtra = "";

  const summaryFields = {
    total_test_samples: sm.total_test_samples,
    average_elicitation_ratio: sm.average_elicitation_ratio,
    average_tkqr: sm.average_tkqr,
    average_ora: sm.average_ora,
    elicitation_ratio_from_totals: sm.elicitation_ratio_from_totals,
  };
  const summaryObj = {};
  Object.keys(summaryFields).forEach((k) => {
    const v = summaryFields[k];
    if (v !== undefined && v !== null) summaryObj[k] = v;
  });
  let leftQuant = {};
  Object.assign(leftQuant, pickQuantitativeEntries(summaryObj));
  leftQuant = omitMetricKeysForDisplay(leftQuant);
  let leftHtml = "";
  if (Object.keys(leftQuant).length) {
    leftHtml += renderMetricsKvGrid(esc(t("metricsColEvaluation")), leftQuant);
  }
  if (!leftHtml.trim()) {
    leftHtml = `<p class="panel-empty-msg">${esc(t("empty"))}</p>`;
  }
  const rightHtml = renderFallibleRewriteSummary(sm.fallible_rewrite_summary);
  const hPrimary = renderMetricsTwoColumn(leftHtml, rightHtml);

  function tbl(title, rows, cols) {
    let h = `<h3>${title}</h3><div class="table-wrap"><table class="data"><thead><tr>`;
    cols.forEach((c) => { h += `<th>${c}</th>`; });
    h += "</tr></thead><tbody>";
    rows.forEach((row) => {
      h += "<tr>";
      row.forEach((cell) => { h += `<td>${cell}</td>`; });
      h += "</tr>";
    });
    h += "</tbody></table></div>";
    return h;
  }

  const ate = sm.action_type_effectiveness || {};
  const ateRows = Object.keys(ate).map((k) => {
    const v = ate[k] || {};
    return [k, v.total, v.effective, (v.effectiveness_ratio != null ? v.effectiveness_ratio.toFixed(3) : "")];
  });
  if (ateRows.length) hExtra += tbl("action_type_effectiveness", ateRows, ["action_type", "total", "effective", "effectiveness_ratio"]);

  const aspe = sm.aspect_type_elicitation || {};
  const aspRows = Object.keys(aspe).map((k) => {
    const v = aspe[k] || {};
    return [k, v.total, v.elicited, (v.elicitation_ratio != null ? v.elicitation_ratio.toFixed(3) : "")];
  });
  if (aspRows.length) hExtra += tbl("aspect_type_elicitation", aspRows, ["aspect", "total", "elicited", "elicitation_ratio"]);

  const apps = sm.application_type_statistics || {};
  const appRows = Object.keys(apps).map((k) => {
    const v = apps[k] || {};
    return [k, v.num_tasks, v.average_elicitation_ratio, v.average_tkqr, v.average_ora];
  });
  if (appRows.length) {
    hExtra += tbl("application_type_statistics", appRows, [
      "application_type", "num_tasks", "avg_elicitation", "avg_tkqr", "avg_ora",
    ]);
  }

  const tr = sm.task_results || [];
  if (!sm.integrated_mode && tr.length) {
    hExtra += "<h3>task_results</h3><div class=\"table-wrap\"><table class=\"data\"><thead><tr>";
    ["task_id", "total_requirements", "total_elicited", "elicitation_ratio", "tkqr", "ora", "num_rounds"].forEach((c) => { hExtra += `<th>${c}</th>`; });
    hExtra += "</tr></thead><tbody>";
    tr.forEach((r) => {
      hExtra += "<tr>";
      [r.task_id, r.total_requirements, r.total_elicited, r.elicitation_ratio, r.tkqr, r.ora, r.num_rounds].forEach((c) => {
        hExtra += `<td>${c}</td>`;
      });
      hExtra += "</tr>";
    });
    hExtra += "</tbody></table></div>";
  }

  if (sm.integrated_mode && tr.length) {
    hExtra += "<h3>integrated task_results</h3><div class=\"table-wrap\"><table class=\"data\"><thead><tr>";
    ["task_id", "injected", "rewrite_ok", "fallible_strict_hit", "oracle_strict_hit"].forEach((c) => {
      hExtra += `<th>${c}</th>`;
    });
    hExtra += "</tr></thead><tbody>";
    tr.forEach((row) => {
      const ev = row.evaluate || {};
      const inj = !!(row.unclear_injected ?? row.unclear_injected_turn);
      hExtra += `<tr><td>${row.task_id || ""}</td><td>${inj}</td><td>${!!row.rewrite_ok}</td>`;
      hExtra += `<td>${ev.fallible_strict_hit}</td><td>${ev.oracle_strict_hit}</td></tr>`;
    });
    hExtra += "</tbody></table></div>";
  }

  const extraTrim = hExtra.trim();
  const wrapExtra = extraTrim
    ? `<div class="results-metrics-extra hidden" aria-hidden="true">${hExtra}</div>`
    : "";
  el.innerHTML = `<div class="results-metrics-primary">${hPrimary}</div>${wrapExtra}`;
  syncMetricsShowFullUI(!!extraTrim);
}

function renderMetricsSummary(sm) {
  const rv = sm.results_view || resultsViewFromTaskType(sm.task_type);
  const smN = { ...sm, results_view: rv };
  if (rv === "codeclarqa") {
    renderMetricsCodeClarQA(smN);
    return;
  }
  if (rv === "clarifygpt") {
    renderMetricsClarifyGPT(smN);
    return;
  }
  renderMetricsDefault(smN);
}

async function loadMetricsByPath(p) {
  const sel = document.getElementById("selMetrics");
  const pathQ = (p != null && String(p).trim())
    ? String(p).trim()
    : (sel && sel.value ? String(sel.value).trim() : "");
  if (!pathQ) {
    const mb = document.getElementById("metricsBody");
    if (mb) mb.innerHTML = `<p class="panel-empty-msg">${t("empty")}</p>`;
    syncMetricsShowFullUI(false);
    return;
  }
  const url = `${API}/api/metrics?path=${encodeURIComponent(pathQ)}`;
  const r = await fetch(url);
  if (!r.ok) {
    document.getElementById("metricsBody").textContent = await r.text();
    syncMetricsShowFullUI(false);
    return;
  }
  const d = await r.json();
  if (d.error) {
    document.getElementById("metricsBody").textContent = pickApiError(d);
    syncMetricsShowFullUI(false);
    return;
  }
  renderMetricsSummary(d.summary || {});
}

document.getElementById("btnLoadDataResults")?.addEventListener("click", async () => {
  await loadDataResultsLists();
  if (!dataFilterTaskType()) return;
  const path = document.getElementById("selMetrics")?.value;
  if (path) await loadMetricsByPath(path);
  const cpath = document.getElementById("selConvFile")?.value;
  if (cpath) await loadConvByPath(cpath);
});
document.getElementById("f_data_task_type")?.addEventListener("change", async () => {
  await loadDataResultsLists();
  if (!dataFilterTaskType()) return;
  const path = document.getElementById("selMetrics")?.value;
  if (path) await loadMetricsByPath(path);
  else {
    const mb = document.getElementById("metricsBody");
    if (mb) mb.innerHTML = `<p class="panel-empty-msg">${t("empty")}</p>`;
    syncMetricsShowFullUI(false);
  }
  const cpath = document.getElementById("selConvFile")?.value;
  if (cpath) await loadConvByPath(cpath);
  else {
    const cb = document.getElementById("convBody");
    if (cb) cb.innerHTML = `<p class="panel-empty-msg">${t("empty")}</p>`;
  }
});
document.getElementById("selMetrics")?.addEventListener("change", (e) => {
  loadMetricsByPath(e.target.value);
});

/* Conversation */
let convData = { tasks: [], path: "" };

function convExpandableForTask(task) {
  if (!task) return false;
  const rv = resultsViewFromTaskType(task.task_type);
  if (rv === "codeclarqa") return false;
  if (rv === "clarifygpt") {
    const conv = task.conversation || [];
    return conv.some((x) => x && (x.phase === "askcq" || x.phase === "synthesize"));
  }
  const hasCtx = !!(task.initial_requirements || ((task.user_stories || []).length > 0));
  const hasTurns = (task.conversation || []).length > 0;
  return hasCtx || hasTurns;
}

function syncConvShowFullUI() {
  const wrap = document.getElementById("convShowFullWrap");
  const cb = document.getElementById("convShowFullCb");
  if (!wrap || !cb) return;
  const taskIdx = parseInt(document.getElementById("selTask")?.value, 10) || 0;
  const task = convData.tasks[taskIdx];
  if (!convExpandableForTask(task)) {
    wrap.classList.add("hidden");
    cb.checked = false;
    return;
  }
  wrap.classList.remove("hidden");
}

function initConvShowFullToggle() {
  const cb = document.getElementById("convShowFullCb");
  if (!cb || cb.dataset.bound === "1") return;
  cb.dataset.bound = "1";
  cb.addEventListener("change", () => {
    renderConv();
  });
}

function turnClass(turn) {
  const inj = turn.unclear_injected;
  const pf = turn.unclear_parse_failed;
  const hit = turn.is_hit;
  if (pf) return "bad";
  if (inj) return "unclear";
  if (hit) return "hit";
  return "nohit";
}

function convSummaryCardHtml(turn) {
  const triggered = !!turn.unclear_injected;
  const rawFinal = String(turn.user_response_final ?? turn.user ?? "").trim();
  const rawClear = String(turn.user_response_clear ?? "").trim();
  // When injection is off, evaluation still uses ``user_response_final`` (= oracle); show it instead of N/A.
  const rew = triggered ? rawFinal : (rawFinal || rawClear || t("naLabel"));
  const yn = triggered ? t("convYes") : t("convNo");
  const c = turnClass(turn);
  return `<div class="conv-summary-card ${c}"><div class="conv-field"><span class="conv-field-label">${esc(t("convFieldTriggered"))}</span>`
    + `<div class="conv-field-val">${esc(yn)}</div></div>`
    + `<div class="conv-field"><span class="conv-field-label">${esc(t("convOriginalQ"))}</span>`
    + `<pre class="conv-field-pre">${esc(String(turn.interviewer || ""))}</pre></div>`
    + `<div class="conv-field"><span class="conv-field-label">${esc(t("convOriginalA"))}</span>`
    + `<pre class="conv-field-pre">${esc(String(turn.user_response_clear || ""))}</pre></div>`
    + `<div class="conv-field"><span class="conv-field-label">${esc(t("convRewrittenA"))}</span>`
    + `<pre class="conv-field-pre">${esc(rew)}</pre></div></div>`;
}

function renderConvClarifyGPT(task, showFull) {
  const box = document.getElementById("convBody");
  let h = "";
  const conv = task.conversation || [];
  const answercq = conv.find((x) => x.phase === "answercq");
  if (answercq) {
    h += convSummaryCardHtml(answercq);
  }
  const askcq = conv.find((x) => x.phase === "askcq");
  const syn = conv.find((x) => x.phase === "synthesize");
  if (showFull && (askcq || syn)) {
    h += `<details class="conv-phase-fold"><summary>${esc(t("convShowFullPipeline"))}</summary>`;
    if (askcq) {
      h += `<h4 class="conv-phase-h">${esc(t("clarPhaseAskcq"))}</h4>`;
      h += `<pre class="trace-pre">${esc(String(askcq.interviewer || "")).slice(0, 16000)}</pre>`;
    }
    if (syn) {
      h += `<h4 class="conv-phase-h">${esc(t("clarPhaseClarification"))}</h4>`;
      h += `<pre class="trace-pre">${esc(String(syn.clarification_block || ""))}</pre>`;
      h += `<h4 class="conv-phase-h">${esc(t("clarPhaseRefined"))}</h4>`;
      h += `<pre class="trace-pre">${esc(String(syn.refined_requirement || ""))}</pre>`;
      h += `<h4 class="conv-phase-h">${esc(t("clarPhaseCode"))} · MBPP ${esc(String(syn.mbpp_execution_passed))}</h4>`;
      h += `<pre class="trace-pre">${esc(String(syn.generated_code || ""))}</pre>`;
    }
    h += "</details>";
  }
  box.innerHTML = h || `<p class="panel-empty-msg">${t("empty")}</p>`;
}

function renderConvCodeClarQA(task) {
  const box = document.getElementById("convBody");
  const turn = (task.conversation || [])[0];
  if (!turn) {
    box.innerHTML = `<p class="panel-empty-msg">${t("empty")}</p>`;
    return;
  }
  box.innerHTML = convSummaryCardHtml(turn);
}

function renderConvReqElicit(task, showFull) {
  const box = document.getElementById("convBody");
  let h = "";
  if (showFull && (task.initial_requirements || (task.user_stories || []).length)) {
    h += `<details class="conv-context-fold"><summary>${esc(t("convTaskContext"))}</summary>`;
    if (task.initial_requirements) h += `<p class="conv-initial-requirements">${esc(task.initial_requirements)}</p>`;
    if ((task.user_stories || []).length) {
      h += "<ul>";
      (task.user_stories || []).forEach((s) => { h += `<li>${esc(s)}</li>`; });
      h += "</ul>";
    }
    h += "</details>";
  }
  (task.conversation || []).forEach((turn) => {
    h += "<div class=\"conv-turn-wrap\">";
    h += `<div class="muted conv-turn-head"><strong>${esc(t("convTurn"))} ${esc(String(turn.turn))}</strong></div>`;
    h += convSummaryCardHtml(turn);
    if (showFull) {
      h += `<details class="json-fold"><summary>${esc(t("convTurnMoreDetail"))}</summary>`;
      h += `<div class="turn-msg turn-msg--interviewer"><div class="turn-msg__label muted">interviewer</div><p>${esc(turn.interviewer || "")}</p></div>`;
      h += `<div class="turn-msg turn-msg--user"><div class="turn-msg__label muted">user</div><p>${esc(turn.user || "")}</p></div>`;
      h += "<table class=\"data\"><tr>";
      h += `<td>action</td><td>${esc(turn.action_type)} / pre: ${esc(turn.pre_action_type)} / qa: ${esc(turn.qa_action_type)}</td></tr>`;
      h += `<tr><td>elicited</td><td>${esc(JSON.stringify(turn.elicited_requirement_ids))}</td></tr>`;
      h += `<tr><td>question_targets</td><td>${esc(String(turn.question_targets_requirement ?? ""))}</td></tr>`;
      h += `<tr><td>relevant_to_url</td><td>${esc(String(turn.is_relevant_to_url ?? ""))}</td></tr>`;
      h += "</table>";
      h += detailsJson("pre_judgement", turn.pre_judgement);
      h += detailsJson("qa_judgement", turn.qa_judgement);
      h += detailsJson("hit_details", turn.hit_details);
      h += detailsJson("unclear_injection", turn.unclear_injection);
      h += "</details>";
    }
    h += "</div>";
  });
  box.innerHTML = h || `<p class="panel-empty-msg">${t("empty")}</p>`;
}

function renderConv() {
  const taskIdx = parseInt(document.getElementById("selTask").value, 10) || 0;
  const task = convData.tasks[taskIdx];
  const box = document.getElementById("convBody");
  if (!task) {
    box.innerHTML = `<p class="panel-empty-msg">${t("empty")}</p>`;
    syncConvShowFullUI();
    return;
  }
  if (!convExpandableForTask(task)) {
    const cb = document.getElementById("convShowFullCb");
    if (cb) cb.checked = false;
  }
  const showFull = !!(document.getElementById("convShowFullCb") && document.getElementById("convShowFullCb").checked);
  const rv = resultsViewFromTaskType(task.task_type);
  if (rv === "clarifygpt") {
    renderConvClarifyGPT(task, showFull);
    syncConvShowFullUI();
    return;
  }
  if (rv === "codeclarqa") {
    renderConvCodeClarQA(task);
    syncConvShowFullUI();
    return;
  }
  renderConvReqElicit(task, showFull);
  syncConvShowFullUI();
}

function detailsJson(name, obj) {
  const s = JSON.stringify(obj, null, 2);
  return `<details class="json-fold"><summary>${name}</summary><pre>${esc(s)}</pre></details>`;
}

function esc(s) {
  const d = document.createElement("div");
  d.textContent = s;
  return d.innerHTML;
}

async function loadConvByPath(p) {
  const pathQ = p != null && String(p).trim() ? String(p).trim() : "";
  if (!pathQ) {
    document.getElementById("convBody").innerHTML = `<p class="panel-empty-msg">${t("empty")}</p>`;
    convData = { tasks: [], path: "" };
    const st = document.getElementById("selTask");
    if (st) st.innerHTML = "";
    syncConvShowFullUI();
    return;
  }
  const url = `${API}/api/conversation?path=${encodeURIComponent(pathQ)}`;
  const r = await fetch(url);
  const d = await r.json();
  if (d.error) {
    document.getElementById("convBody").textContent = pickApiError(d);
    syncConvShowFullUI();
    return;
  }
  convData.tasks = d.tasks || [];
  const st = document.getElementById("selTask");
  st.innerHTML = "";
  convData.tasks.forEach((tk, i) => {
    const o = document.createElement("option");
    o.value = String(i);
    o.textContent = tk.task_id || `task ${i}`;
    st.appendChild(o);
  });
  renderConv();
}

document.getElementById("selTask")?.addEventListener("change", renderConv);
document.getElementById("selConvFile")?.addEventListener("change", (e) => {
  loadConvByPath(e.target.value);
});

/* Settings modal (appearance & language only) */
const modal = document.getElementById("modalSettings");
document.getElementById("openSettings")?.addEventListener("click", () => {
  try {
    applyI18n(document.getElementById("modalSettings") || document.body);
  } catch (e) {
    console.warn("applyI18n (settings)", e);
  }
  flashModalSaveFeedback(document.getElementById("settingsSaveFeedback"), "", 0);
  modal.classList.add("open");
  modal.setAttribute("aria-hidden", "false");
});
function closeSettings() {
  modal.classList.remove("open");
  modal.setAttribute("aria-hidden", "true");
}
document.getElementById("btnCloseSettings")?.addEventListener("click", closeSettings);
document.getElementById("btnSettingsCloseX")?.addEventListener("click", closeSettings);
document.getElementById("btnSaveSettings")?.addEventListener("click", () => {
  setLs("appearance", document.getElementById("set_appearance").value);
  setLs("lang", document.getElementById("set_lang").value);
  document.documentElement.lang = getLs("lang", "en") === "zh" ? "zh-CN" : "en";
  applyTheme();
  applyI18n(document.body);
  syncDatasetFilePickDisplay();
  syncRunAdvancedTempsUi();
  updateRewriteApiConfigStatus();
  const ulv = document.getElementById("f_unclear_lvl")?.value;
  if (ulv) {
    rebuildUnclearLevelOptions(ulv);
    syncFallibleCustomUi();
  }
  syncSampleFullUi();
  refreshRunTaskTypeSelectLabels();
  loadDatasets().catch(() => {});
  const mpath = document.getElementById("selMetrics")?.value;
  if (mpath) loadMetricsByPath(mpath);
  const cpath = document.getElementById("selConvFile")?.value;
  if (cpath) loadConvByPath(cpath);
  const fb = document.getElementById("settingsSaveFeedback");
  flashModalSaveFeedback(fb, t("saveFeedbackOk"), MODAL_FEEDBACK_MS);
  setTimeout(() => {
    closeSettings();
    if (fb) flashModalSaveFeedback(fb, "", 0);
  }, 450);
});

/** Single fixed demo: same Q + oracle for all error types; user picks error_type in the form. */
const REWRITE_DEMO = {
  q:
    "When you upload a policy, what metadata (if any) do you want to capture to help you find it later—e.g., title, source URL, publication/effective date, jurisdiction, tags/keywords—and do you need full-text search across your uploaded policies?",
  oracle:
    "I definitely need full-text search so I can find specific policies later. I think just a title and the date would be enough for metadata, nothing too complicated.",
};

function loadRewriteDemoExample() {
  const qEl = document.getElementById("rw_question");
  const oEl = document.getElementById("rw_oracle");
  if (qEl) qEl.value = REWRITE_DEMO.q;
  if (oEl) oEl.value = REWRITE_DEMO.oracle;
}

document.getElementById("btnRewriteLoadExample")?.addEventListener("click", () => {
  loadRewriteDemoExample();
});

document.getElementById("btnRewriteGo")?.addEventListener("click", async () => {
  await refreshGuiConfigCache(selectedRunTaskType());
  const errEl = document.getElementById("rewriteErr");
  if (errEl) {
    errEl.textContent = "";
    errEl.className = "form-error";
  }
  const mc = readRewriteModelForRequest();
  const effModel = (mc.model || "").trim();
  const body = {
    api_key: mc.api_key || "",
    base_url: mc.base_url || "",
    model: effModel,
    user_model: effModel,
    user_temperature: mc.user_temperature,
    max_tokens: mc.max_tokens,
    timeout: mc.timeout,
    oracle_user_answer: document.getElementById("rw_oracle").value,
    system_question: document.getElementById("rw_question").value,
    error_type: document.getElementById("rw_error").value,
    task_type: selectedRunTaskType() || "generic_user_answer",
  };
  let r;
  let j;
  try {
    r = await fetch(`${API}/api/rewrite-example`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    j = await r.json();
  } catch (e) {
    if (errEl) errEl.textContent = t("runNetworkError");
    return;
  }
  if (r.status >= 400) {
    if (errEl) errEl.textContent = pickApiError(j) || String(r.status);
    return;
  }
  if (j.hint_key || j.hint) {
    const msg = j.hint_key ? t(j.hint_key) : j.hint;
    if (errEl) {
      errEl.textContent = msg;
      errEl.className = "hint";
    }
    document.getElementById("rw_out_answer").textContent = "";
    document.getElementById("rw_out_strict").textContent = "";
    return;
  }
  if (!j.ok) {
    if (errEl) errEl.textContent = pickApiError(j) || t("rewriteGenerateFailed");
    return;
  }
  if (errEl) errEl.textContent = "";
  document.getElementById("rw_out_answer").textContent = j.fallible_user_answer || "";
  document.getElementById("rw_out_strict").textContent = (j.details && j.details.strict_note) || "";
});



async function init() {
  applyTheme();
  loadFormFromStorage();
  try {
    applyI18n(document.body);
  } catch (e) {
    console.warn("applyI18n (first pass)", e);
  }
  syncDatasetFilePickDisplay();
  await loadDefaults();
  try {
    applyI18n(document.body);
  } catch (e) {
    console.warn("applyI18n (after defaults)", e);
  }
  syncDatasetFilePickDisplay();
  await loadTaskTypesUi();
  hydrateRewriteApiFormInitial();
  initDataMetricsConvSplit();
  initMetricsShowFullToggle();
  initConvShowFullToggle();
  syncSampleFullUi();
  bindSamplePresetButtons();
  await loadDatasets();
  syncDatasetFilePickDisplay();
  await loadDataResultsLists();
  if (matchMedia) {
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
      if (getLs("appearance", "system") === "system") applyTheme();
    });
  }
  if (dataFilterTaskType()) {
    try {
      await loadMetricsByPath();
    } catch (e) {
      console.warn(e);
    }
  }
  document.querySelectorAll('[id^="testApiResultAdv_"]').forEach((el) => { el.textContent = ""; });
}
init().catch((e) => {
  console.error(e);
  const te = document.getElementById("taskTypeErr");
  if (te && !te.textContent) {
    te.textContent = `${t("taskTypesLoadFailed")} ${e && e.message ? e.message : String(e)}`;
  }
});
