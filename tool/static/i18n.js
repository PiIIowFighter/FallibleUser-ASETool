const I18N = {
  en: {
    appTitle: "FallibleUser Tool",
    runSectionTitle: "Run & status",
    logSectionTitle: "Job log",
    navRun: "Run Evaluation",
    navRewriteExample: "Rewrite Example",
    navData: "Results",
    apiConfigTitle: "API configuration",
    apiConfigOpen: "api configuration",
    apiConfigOk: "OK",
    apiConfigErr: "Incomplete",
    apiConfigNa: "—",
    advSampleSectionTitle: "Sampling",
    sampleSeedLabel: "Sample seed",
    advancedParamsTitle: "Other parameters",
    saveGuiConfigDisk: "Save to disk",
    saveFeedbackOk: "Saved.",
    rewriteApiConfigOpen: "api configuration",
    rewriteApiConfigTitle: "Rewrite: API & generation",
    rewriteSaveBrowser: "Save",
    rewriteSaveFeedbackOk: "Saved in this browser.",
    dataTaskFilter: "Task type filter",
    dataTaskFilterPlaceholder: "— Task type —",
    dataMetricsSection: "Metrics",
    dataConvSection: "Conversations",
    dataPaneDividerAria: "Resize Metrics / Conversations",
    dataPaneDividerTitle: "Drag to resize; double-click resets",
    refreshResultLists: "Refresh file lists",
    settings: "Settings",
    close: "Close",
    cardExperiment: "Run settings",
    cardFallible: "Fallible User",
    upload: "Upload",
    chooseDatasetFile: "Choose file",
    noDatasetFilePicked: "No file chosen",
    uploadFail: "Upload failed.",
    samplePreset: "Sample",
    sampleInputAllValue: "ALL",
    sampleAll: "all",
    advancedRunSettings: "Advanced run settings",
    fallibleNewPreset: "new",
    fallibleCustomModalTitle: "New custom preset",
    cancel: "Cancel",
    clarifygptAdvSection: "ClarifyGPT / MBPP",
    clarifygptInferenceKey: "Inference type",
    regenerateAskcq: "Regenerate askcq",
    oracleFromLlm: "Oracle from LLM",
    noSynthesize: "Skip synthesize",
    mbppSourceJsonl: "MBPP source jsonl",
    mbppPredictJsonl: "MBPP predict jsonl",
    execTimeout: "MBPP exec timeout (s)",
    interviewerMaxTokens: "Interviewer max_tokens",
    clarMetricsPerTask: "Per-task",
    clarMetricsTraceFold: "ClarifyGPT trace",
    resultsShowFullMetrics: "Full",
    metricsColEvaluation: "Evaluation metrics",
    metricsColFallible: "Fallible rewrite stats",
    metricsRewriteBackCount: "Rewrite-back count",
    resultsExcerpts: "excerpts",
    convOriginalQ: "Original question",
    convOriginalA: "Oracle answer",
    convRewrittenA: "Rewritten answer",
    convFieldTriggered: "Unclear injection",
    convYes: "Yes",
    convNo: "No",
    naLabel: "N/A",
    convTaskContext: "Task context",
    convTurn: "Turn",
    convTurnMoreDetail: "Turn details",
    convShowFullPipeline: "Full pipeline",
    clarPhaseAskcq: "askcq",
    clarPhaseClarification: "Clarification synthesis",
    clarPhaseRefined: "Refined requirement",
    clarPhaseCode: "raw_code_completion",
    clarAnswersOracleBlock: "answercq — oracle",
    clarAnswersFallibleBlock: "answercq — fallible",
    presetNameLabel: "Preset name",
    sampleCustomInvalid: "Enter a positive sample size.",
    maxStepsInvalid: "Max steps: integer (-1 = unlimited).",
    presetNameReserved: "Reserved name; choose another.",
    pTriggerRange: "p_trigger ∈ [0,1].",
    presetNotFound: "Preset missing. Refresh or pick another.",
    codeclarCodegenEval: "LLM codegen + exact_match",
    codeclarPredictPath: "Predictions path",
    weightSumError: "Weights must sum to 1 (±1e-5).",
    apiKey: "API Key",
    baseUrl: "Base URL",
    model: "Interviewer model",
    judgeModel: "Judge model",
    userModel: "User model",
    testApi: "Test API",
    testing: "Testing…",
    dataset: "Dataset",
    datasetRemoveAria: "Delete dataset from disk",
    datasetDeleteModalTitle: "Delete dataset",
    datasetDeleteConfirmBtn: "Delete",
    datasetDeleteConfirm: "Delete dataset from disk? Cannot undo.",
    datasetDeleteFailed: "Could not delete dataset.",
    maxSteps: "Max steps",
    tempInterviewer: "Interviewer temp",
    tempJudge: "Judge temp",
    tempUser: "User temp",
    maxTokens: "max_tokens",
    timeout: "Timeout (s)",
    unclearOn: "Fallible injection",
    unclearLevel: "Level",
    pTrigger: "p_trigger",
    wSlot: "slot_omission",
    wSpec: "specificity_reduction",
    wRef: "referential_ambiguity",
    startRun: "Start run",
    jobId: "Job",
    status: "Status",
    appearance: "Appearance",
    appearanceSystem: "System",
    appearanceLight: "Light",
    appearanceDark: "Dark",
    language: "Language",
    langOptionEn: "English",
    langOptionZh: "Chinese",
    save: "Save",
    empty: "No data",
    stopRun: "Stop",
    starting: "Starting…",
    stopFailed: "Could not stop job",
    runNetworkError: "Request failed. Is the server running?",
    saveCustomPreset: "Save preset",
    deleteCustomPreset: "Delete preset",
    customPresetNamePh: "Preset name",
    customPresetUnnamed: "preset",
    rewriteExample: "Rewrite example",
    rewriteSlotOmissionNeedSlots: "slot_omission needs ≥2 slots.",
    rewriteGenerateFailed: "No usable rewrite. Retry or tune parameters.",
    errorTypeLabel: "Error type",
    oracleUserAnswer: "Oracle user answer",
    fallibleUserAnswerOut: "Fallible answer",
    systemQuestion: "System question",
    generateRewrite: "Generate",
    loadRewriteDemo: "Load demo",
    taskTypeCardTitle: "Task type",
    taskType: "Task type",
    taskTypeDisabledBanner: "Unavailable: data or config missing.",
    taskTypesLoadFailed: "Could not load task types.",
    datasetLoadFailed: "Could not load datasets.",
    taskTypeDisabledSuffix: "not local",
    modelRoleInterviewer: "Interviewer",
    modelRoleJudge: "Judge",
    modelRoleUser: "User (simulator)",
    seedFallibleLabel: "Fallible seed",
  },
};

// zh locale mirrors en (repository policy: no CJK in shipped strings)
I18N.zh = Object.assign({}, I18N.en);

function currentLangSafe() {
  try {
    return localStorage.getItem("lang") || "en";
  } catch {
    return "en";
  }
}

function t(key) {
  const lang = currentLangSafe();
  return (I18N[lang] && I18N[lang][key]) || (I18N.en && I18N.en[key]) || key;
}

function applyI18n(root) {
  const r = root || document;
  r.querySelectorAll("[data-i18n]").forEach((el) => {
    const k = el.getAttribute("data-i18n");
    if (k) el.textContent = t(k);
  });
  r.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
    const k = el.getAttribute("data-i18n-placeholder");
    if (k) el.setAttribute("placeholder", t(k));
  });
  r.querySelectorAll("option[data-i18n]").forEach((el) => {
    const k = el.getAttribute("data-i18n");
    if (k) el.textContent = t(k);
  });
  r.querySelectorAll("[data-i18n-aria-label]").forEach((el) => {
    const k = el.getAttribute("data-i18n-aria-label");
    if (k) el.setAttribute("aria-label", t(k));
  });
  r.querySelectorAll("[data-i18n-title]").forEach((el) => {
    const k = el.getAttribute("data-i18n-title");
    if (k) el.setAttribute("title", t(k));
  });
}
