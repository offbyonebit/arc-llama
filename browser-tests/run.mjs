import { testChatQueueAutoSend, testChatQueueStopRestores, testChatQueueSwitchRestores, testChatQueueRemove, testChatQueueErrorRestores, testChatQueueStopRestoresAll } from "./queue-cases.mjs";
import { testSettingsLivePreview, testSettingsPendingReload, testSettingsUnloadedNoReload, testSettingsAutomaticReload, testBlineSettingsOnlyWorkingFields, testBlineVisionCapabilitiesAndPresetToggle, testPg26SettingsReloadOutcomeAndRevert } from "./settings-preview-cases.mjs";
import { testOfficeTextAttachment } from "./office-attachment-cases.mjs";
import { testKnownBadRuntimeRefusal } from "./onboarding-cases.mjs";
import { testRuntimeCorrectnessWarning, testRuntimeCorrectnessWarningUpdatesOnPoll, testNewModelGarbageWarningNoRollback, testBlineCorrectnessWarningAndUnavailable } from "./correctness-cases.mjs";
import { testSpeechLocalOnlyAndToggle, testSpeechNoLocalVoice, testSpeechVoicePickerAndReplacement, testSpeechVoicesChangingNeverFallback, testSpeechBlockedPreferenceStorage } from "./speech-cases.mjs";
import { testGuidedDynamicCatalogStates, testGuidedFirstAnswer, testGuidedPauseRetryAndErrors, testGuidedHardwareAndSmallScreen, testWelcomePreservesDraftAndDoesNotClaimFailureAsSuccess, testWelcomeNeedsCompleteNonemptyReply, testGuidedHidesEmptyLibraryUntilSetupAnswers, testGuidedLibraryReturnsWhenSetupStatusFails, testChatWithoutModelsPointsToSetup, testWorkNavHiddenWhenWorkIsOff, testWorkNavShownWhenWorkIsOn } from "./onboarding-cases.mjs";
import { testChatSseFraming, testChatSseErrorsKeepPartial, testBl12PromptProgress, testPg21LongThinkingAndFrameBatching } from "./streaming-cases.mjs";
import { testWorkAgentInstallFlow, testWorkAgentInstallCancelKeepsSelection, testWorkOffersManagedCopyBesideOwnOpenCode, testSystemAgentsPanel, testSystemAgentsOffWithoutExperimental, testSystemWorkSetting } from "./harness-install-cases.mjs";
import { testPaperPickerListVisibility, testPaperDiscoverNavigation, testPaperShellAndModelPicker, testPaperMobileSheets, testPaperRealClaimsAndContext, testPaperModelLoadStop, testPaperModelDelete, testPaperSystemSectionsAligned, testPaperWorkModelPicker, testThanksgivingTurkeyOnce, testDownloadCancel, testAmbientOnce } from "./paper-cases.mjs";
import { testChatPollKeepsExactBudget, testChatPollKeepsSettingsOpen, testModelPanelKeepsFocusAcrossPolls, testActionResultSurvivesNextPoll, testWorkClockKeepsApprovalFocus } from "./smooth-cases.mjs";
import { testPerModelRuntimeSettings, testRuntimeOverridesSurviveUnrelatedEdits, testModelThinkingBudgetSettings, testRuntimeRollback, testWatchdogRecoveryWarning, testPhoneNetworkAndManifest } from "./runtime-cases.mjs";
import { testChatBasicsSearch, testChatBasicsCopy, testChatBasicsMarkdownExport, testPg29LinksAndCopy } from "./chat-basics-cases.mjs";
// Browser regression runner. Importing shared harness/cases starts no browser or server.
import { chromium } from "playwright";
import { testChatModelLinkMatchesNames, testChatModelLinkSkipsMalformedAliases, testChatSettingsFieldsDoNotOverlap, testDashboardFitHasNoStrayDot } from "./windows-run-cases.mjs";
import { installApiMocks, recordSessionTokenCalls, startStaticServer } from "./harness.mjs";
import {
  testChatSingleReplyLifecycle,
  testChatSelection,
  testChatHistoryComponents,
  testChatRename,
  testPasteImage,
  testChatSend,
  testPhoneChatWithoutAdmin,
  testFirstKeyLoadsModelsAfterConcurrent401,
  testChatEngineSpeedAndCtxEstimates,
  testChatShowsStartupDeviceWarningOnce,
  testThinkToggle,
  testKeyboardHistoryAndDeleteConfirmation,
  testMobileComposerFont,
  testReplyReadyAnnouncement,
  testStructuredLoadFailure,
  testRefreshPreservesEdits,
  testDraftSurvivesModelSwitchAndSlashPath,
  testKeyboardNavigation,
  testSettingsSurviveStatusPoll,
  testRetrySendsOriginalTurnOnce,
  testMemoryFitAndSavedSettings,
  testRegenerateAndEdit,
  testStopKeepsPartialAnswer,
  testBudgetShownBeforeSending,
  testPresetShapesRequest,
  testTextAttachmentExtensionFallback,
  testImagesNeedVisionModel,
  testLargePhotoResizedAndBudgetDropsImageData,
  testWebpConvertedToJpegOrPng,
  testUnreadableAttachmentsBlockedAndVisible,
  testChatHidesEmbeddingAndRerankerModels,
  testThinkSwitchAdaptsToModel,
  testChatFailedReadKeepsMessagesAndRetries,
  testChatTwoTabsAndRenameVersioning,
  testChatReloadKeepsOpenChatAndPartial,
  testChatTitlesNoEmptiesAndNewFolder,
  testChatHistoryShowsAllAndRestoresModel,
  testPg17ChatLiveModelsAndConnection,
} from "./chat-cases.mjs";
import {
  testWorkGenerationSpeedCounter,
  testWorkNativeHarnessHistory,
  testWorkSessionDuplicatesAreExpandable,
  testWorkRunCarriesItsStableConversationId,
  testWorkLinkedHarnessSessionsStayAccessible,
  testWorkHermesHarness,
  testWorkHermesUnavailable,
  testWorkViewHiddenUnlessExperimental,
  testWorkDraftSurvivesReload,
  testWorkResumeAndVisibleContext,
  testWorkLiveActivityAndFullPrompt,
  testChatLiveActivity,
  testWorkContextIgnoresStaleBudgets,
  testWorkModeApprovalAndUndo,
  testWorkModeDeniedAndStopped,
  testWorkModeModelAsksAQuestion,
  testWorkModeServerRejectsMissingFolder,
  testWorkModeEndedWithoutResultIsAnError,
  testWorkModeOffersClosestFolder,
  testWorkModeRemembersTypedFolder,
  testWorkModeDeletedFolderFallsBackToHome,
  testWorkModeAutoApprove,
  testWorkModeAutoApproveHiddenOnOldServer,
  testWorkModeKeepsTheConversation,
  testWorkModeOutsideFolderIsSaidPlainly,
  testWorkModeCompactReplacesEarlierTurns,
  testWorkSlashMenuListsHarnessCommands,
  testWorkSlashCommandRunsInTheHarness,
  testWorkSessionsAreSavedAndReopened,
  testWorkLongSessionDrawsOnlyWhatChanged,
  testWorkUndoRetryAfterFailure,
  testWorkUndoReloadBeforePersistShowsRestored,
  testWorkToolProfilesLimitWhatARunCanUse,
  testWorkProfilesRecoverFromDiscoveryFailure,
  testWorkWarnsOnModelWithoutToolSupport,
  testWorkProfilesIgnoreClosedDiscovery,
  testPg28WorkApprovalRetryAndDeleteConfirm,
} from "./work-cases.mjs";
import {
  testDashboardMeasurements,
  testPackageUpdateNotice,
  testDashboardFitAndEmptyMeasurements,
  testDashboardPluginLayoutController,
  testFrontendIntegrationController,
  testFrontendRecipes,
  testDashboardGenerationTrend,
  testDashboardNavigationAndBlockedModel,
  testFirstRunJourney,
  testFirstRunBlockers,
  testPollingEfficiency,
  testQueuedStatusRefresh,
  testHiddenTabPolling,
  testModelCardBackendDetails,
  testSystemReadinessSkipsDisabledGpu,
  testStartupDeviceWarningOnModelsPage,
} from "./dashboard-cases.mjs";
import {
  testCompatibilityAbandonedChecks,
  testRuntimeCompatibilityGuidance,
  testLibraryPublisherAvatars,
  testLibrarySearchAndDownload,
  testModelChoiceExplanations,
  testDownloadRecovery,
  testMissingFileRecovery,
  testDiscoverShelves,
  testDiscoverShelvesOffline,
  testDiscoverWaitsForAdminToken,
  testDiscoverScopeAndRefresh,
  testDiscoverDraftOptionOnMainCard,
  testBLineAsksBeforeDownloading,
  testLibraryDiskDeleteMessages,
  testInterruptedDownloadResumeAndDelete,
} from "./library-cases.mjs";

import {
  testCompactionUndoFailureAndEdit,
  testCompactionRequiresPersistenceAck,
  testCompactionRoundTrip,
  testCompactionReloadAndClear,
  testCompactionFailures,
  testCompactionSaveFailure,
  testCompactionCancelAndGuards,
  testCompactionOversizedAndImages,
  testCompactionRecentTooLarge,
} from "./compaction-cases.mjs";

import { testInterruptedAnswerPersists, testStoppedAnswerPersists, testExactBudgetAndReplyLimit,
  testBudgetDiscardsStaleResponses, testDownloadFolderAndRetry, testBlineExactBudgetAnd400CompactCard } from "./release-cases.mjs";

import { testWorkProjectsJobsAndReview, testWorkManualTokenLoadsModels, testWorkAttemptSettingsAndResults } from "./workbench-cases.mjs";
import {
  testReloadMidAnswerRecovers,
  testSwitchModelsAndChat,
  testSettingSticksAfterReload,
  testChatEngineErrorClearMessage,
} from "./core-flows-cases.mjs";

const TESTS = [
  ["chat-queue-auto-send", testChatQueueAutoSend],
  ["chat-queue-stop-restores", testChatQueueStopRestores],
  ["chat-queue-switch-restores", testChatQueueSwitchRestores],
  ["chat-queue-remove", testChatQueueRemove],
  ["chat-queue-error-restores", testChatQueueErrorRestores],
  ["chat-queue-stop-restores-all", testChatQueueStopRestoresAll],
  ["chat-model-link-matches-names", testChatModelLinkMatchesNames],
  ["chat-model-link-skips-malformed-aliases", testChatModelLinkSkipsMalformedAliases],
  ["chat-settings-fields-do-not-overlap", testChatSettingsFieldsDoNotOverlap],
  ["dashboard-fit-has-no-stray-dot", testDashboardFitHasNoStrayDot],
  ["settings-live-preview", testSettingsLivePreview],
  ["settings-pending-reload", testSettingsPendingReload],
  ["settings-unloaded-no-reload", testSettingsUnloadedNoReload],
  ["settings-automatic-reload", testSettingsAutomaticReload],
  ["pg26-settings-reload-outcome-and-revert", testPg26SettingsReloadOutcomeAndRevert],
  ["bl03-bline-settings-only-working-fields", testBlineSettingsOnlyWorkingFields],
  ["bl11-bline-vision-capabilities-and-preset-toggle", testBlineVisionCapabilitiesAndPresetToggle],
  ["office-text-attachment", testOfficeTextAttachment],
  ["known-bad-runtime-refusal", testKnownBadRuntimeRefusal],
  ["runtime-correctness-warning", testRuntimeCorrectnessWarning],
  ["runtime-correctness-warning-redraw", testRuntimeCorrectnessWarningUpdatesOnPoll],
  ["new-model-garbage-warning-no-rollback", testNewModelGarbageWarningNoRollback],
  ["bline-correctness-warning-and-unavailable", testBlineCorrectnessWarningAndUnavailable],
  ["speech-local-only-toggle", testSpeechLocalOnlyAndToggle],
  ["speech-no-local-voice", testSpeechNoLocalVoice],
  ["speech-picker-replacement", testSpeechVoicePickerAndReplacement],
  ["speech-voices-change", testSpeechVoicesChangingNeverFallback],
  ["speech-blocked-storage", testSpeechBlockedPreferenceStorage],
  ["guided-dynamic-catalog", testGuidedDynamicCatalogStates],
  ["guided-first-answer", testGuidedFirstAnswer],
  ["guided-hides-empty-library", testGuidedHidesEmptyLibraryUntilSetupAnswers],
  ["smooth-chat-budget-poll", testChatPollKeepsExactBudget],
  ["smooth-chat-settings-poll", testChatPollKeepsSettingsOpen],
  ["smooth-model-panel-focus", testModelPanelKeepsFocusAcrossPolls],
  ["smooth-action-result-poll", testActionResultSurvivesNextPoll],
  ["smooth-work-clock-focus", testWorkClockKeepsApprovalFocus],
  ["guided-library-on-status-failure", testGuidedLibraryReturnsWhenSetupStatusFails],
  ["chat-without-models-points-to-setup", testChatWithoutModelsPointsToSetup],
  ["work-nav-hidden-when-off", testWorkNavHiddenWhenWorkIsOff],
  ["work-nav-shown-when-on", testWorkNavShownWhenWorkIsOn],
  ["guided-pause-retry-errors", testGuidedPauseRetryAndErrors],
  ["guided-hardware-small-screen", testGuidedHardwareAndSmallScreen],
  ["welcome-preserves-draft-failure", testWelcomePreservesDraftAndDoesNotClaimFailureAsSuccess],
  ["welcome-complete-nonempty", testWelcomeNeedsCompleteNonemptyReply],
  ["chat-sse-framing", testChatSseFraming],
  ["chat-sse-errors-keep-partial", testChatSseErrorsKeepPartial],
  ["bl12-prompt-progress", testBl12PromptProgress],
  ["pg21-long-thinking-and-frame-batching", testPg21LongThinkingAndFrameBatching],
  ["work-hermes-harness", testWorkHermesHarness],
  ["work-hermes-unavailable", testWorkHermesUnavailable],
  ["work-live-activity-full-prompt", testWorkLiveActivityAndFullPrompt],
  ["chat-single-reply-lifecycle", testChatSingleReplyLifecycle],
  ["chat-basics-search", testChatBasicsSearch],
  ["chat-basics-copy", testChatBasicsCopy],
  ["chat-basics-markdown-export", testChatBasicsMarkdownExport],
  ["pg29-links-and-copy", testPg29LinksAndCopy],
  ["chat-live-activity", testChatLiveActivity],
  ["work-resume-visible-context", testWorkResumeAndVisibleContext],
  ["work-context-stale-budgets", testWorkContextIgnoresStaleBudgets],
  ["paper-picker-list-visibility", testPaperPickerListVisibility],
  ["paper-discover-navigation", testPaperDiscoverNavigation],
  ["paper-shell-model-picker", testPaperShellAndModelPicker],
  ["thanksgiving-turkey-once", testThanksgivingTurkeyOnce],
  ["ambient-once", testAmbientOnce],
  ["paper-mobile-sheets", testPaperMobileSheets],
  ["paper-claims-context", testPaperRealClaimsAndContext],
  ["paper-model-load-stop", testPaperModelLoadStop],
  ["paper-model-delete", testPaperModelDelete],
  ["download-cancel", testDownloadCancel],
  ["paper-system-sections-aligned", testPaperSystemSectionsAligned],
  ["paper-work-model-picker", testPaperWorkModelPicker],
  ["work-attempt-settings-and-results", testWorkAttemptSettingsAndResults],
  ["work-projects-jobs-and-review", testWorkProjectsJobsAndReview],
  ["work-manual-token-loads-models", testWorkManualTokenLoadsModels],
  ["interrupted-answer-persists", testInterruptedAnswerPersists],
  ["stopped-answer-persists", testStoppedAnswerPersists],
  ["exact-budget-and-reply-limit", testExactBudgetAndReplyLimit],
  ["bline-exact-budget-and-400-compact-card", testBlineExactBudgetAnd400CompactCard],
  ["budget-discards-stale-responses", testBudgetDiscardsStaleResponses],
  ["download-folder-and-retry", testDownloadFolderAndRetry],
  ["compaction-requires-persistence-ack", testCompactionRequiresPersistenceAck],
  ["compaction-undo-failure-and-edit", testCompactionUndoFailureAndEdit],
  ["compaction-roundtrip", testCompactionRoundTrip],
  ["compaction-reloadandclear", testCompactionReloadAndClear],
  ["compaction-failures", testCompactionFailures],
  ["compaction-savefailure", testCompactionSaveFailure],
  ["compaction-cancelandguards", testCompactionCancelAndGuards],
  ["compaction-oversizedandimages", testCompactionOversizedAndImages],
  ["compaction-recenttoolarge", testCompactionRecentTooLarge],

  ["recovery-download", testDownloadRecovery],
  ["recovery-missing-file", testMissingFileRecovery],
  ["polling-efficiency", testPollingEfficiency],
  ["polling-queued-status", testQueuedStatusRefresh],
  ["polling-hidden-tab", testHiddenTabPolling],
  ["model-choice-explanations", testModelChoiceExplanations],
  ["first-run-journey", testFirstRunJourney],
  ["first-run-blockers", testFirstRunBlockers],
  ["chat-selection", testChatSelection],
  ["chat-history-components", testChatHistoryComponents],
  ["chat-rename", testChatRename],
  ["paste-image", testPasteImage],
  ["image-resize-and-budget", testLargePhotoResizedAndBudgetDropsImageData],
  ["webp-converted-to-jpeg-or-png", testWebpConvertedToJpegOrPng],
  ["chat-send", testChatSend],
  ["phone-chat-without-admin", testPhoneChatWithoutAdmin],
  ["first-key-loads-models", testFirstKeyLoadsModelsAfterConcurrent401],
  ["pg17-chat-live-models-and-connection", testPg17ChatLiveModelsAndConnection],
  ["chat-engine-speed-and-ctx-estimates", testChatEngineSpeedAndCtxEstimates],
  ["chat-startup-device-warning-once", testChatShowsStartupDeviceWarningOnce],
  ["think-toggle", testThinkToggle],
  ["keyboard-history-delete-confirmation", testKeyboardHistoryAndDeleteConfirmation],
  ["mobile-composer-font", testMobileComposerFont],
  ["reply-ready-announcement", testReplyReadyAnnouncement],
  ["structured-load-failure", testStructuredLoadFailure],
  ["refresh-preserves-edits", testRefreshPreservesEdits],
  ["draft-survives-switch-and-slash-path", testDraftSurvivesModelSwitchAndSlashPath],
  ["keyboard-navigation", testKeyboardNavigation],
  ["settings-survive-status-poll", testSettingsSurviveStatusPoll],
  ["per-model-runtime-settings", testPerModelRuntimeSettings],
  ["model-thinking-budget-settings", testModelThinkingBudgetSettings],
  ["runtime-rollback", testRuntimeRollback],
  ["per-model-runtime-unrelated-edits", testRuntimeOverridesSurviveUnrelatedEdits],
  ["watchdog-recovery-warning", testWatchdogRecoveryWarning],
  ["phone-network-and-manifest", testPhoneNetworkAndManifest],
  ["retry-original-turn-once", testRetrySendsOriginalTurnOnce],
  ["dashboard-measurements", testDashboardMeasurements],
  ["package-update-notice", testPackageUpdateNotice],
  ["memory-fit-and-saved-settings", testMemoryFitAndSavedSettings],
  ["dashboard-fit-and-empty-measurements", testDashboardFitAndEmptyMeasurements],
  ["dashboard-navigation-and-blocked-model", testDashboardNavigationAndBlockedModel],
  ["dashboard-generation-trend", testDashboardGenerationTrend],
  ["work-undo-retry-after-failure", testWorkUndoRetryAfterFailure],
  ["work-undo-reload-before-persist", testWorkUndoReloadBeforePersistShowsRestored],
  ["system-readiness-skips-disabled-gpu", testSystemReadinessSkipsDisabledGpu],
  ["startup-device-warning-models", testStartupDeviceWarningOnModelsPage],
  ["model-card-backend-details", testModelCardBackendDetails],
  ["compatibility-abandoned-checks", testCompatibilityAbandonedChecks],
  ["runtime-compatibility-guidance", testRuntimeCompatibilityGuidance],
  ["library-publisher-avatars", testLibraryPublisherAvatars],
  ["library-search-and-download", testLibrarySearchAndDownload],
  ["discover-shelves", testDiscoverShelves],
  ["discover-shelves-offline", testDiscoverShelvesOffline],
  ["discover-waits-for-admin-token", testDiscoverWaitsForAdminToken],
  ["discover-scope-and-refresh", testDiscoverScopeAndRefresh],
  ["discover-draft-option", testDiscoverDraftOptionOnMainCard],
  ["bline-asks-before-downloading", testBLineAsksBeforeDownloading],
  ["library-disk-delete-messages", testLibraryDiskDeleteMessages],
  ["dashboard-plugin-layout-controller", testDashboardPluginLayoutController],
  ["frontend-integration-controller", testFrontendIntegrationController],
  ["frontend-recipes", testFrontendRecipes],
  ["regenerate-and-edit", testRegenerateAndEdit],
  ["stop-keeps-partial-answer", testStopKeepsPartialAnswer],
  ["budget-before-sending", testBudgetShownBeforeSending],
  ["preset-shapes-request", testPresetShapesRequest],
  ["text-attachment-extension-fallback", testTextAttachmentExtensionFallback],
  ["images-need-vision-model", testImagesNeedVisionModel],
  ["work-hidden-unless-experimental", testWorkViewHiddenUnlessExperimental],
  ["work-draft-survives-reload", testWorkDraftSurvivesReload],
  ["work-approval-and-undo", testWorkModeApprovalAndUndo],
  ["work-denied-and-stopped", testWorkModeDeniedAndStopped],
  ["work-model-asks-a-question", testWorkModeModelAsksAQuestion],
  ["work-server-rejects-missing-folder", testWorkModeServerRejectsMissingFolder],
  ["work-ended-without-result", testWorkModeEndedWithoutResultIsAnError],
  ["work-auto-approve", testWorkModeAutoApprove],
  ["work-auto-approve-hidden-on-old-server", testWorkModeAutoApproveHiddenOnOldServer],
  ["work-keeps-the-conversation", testWorkModeKeepsTheConversation],
  ["work-outside-folder-is-said-plainly", testWorkModeOutsideFolderIsSaidPlainly],
  ["work-offers-closest-folder", testWorkModeOffersClosestFolder],
  ["work-remembers-typed-folder", testWorkModeRemembersTypedFolder],
  ["work-deleted-folder-falls-back-home", testWorkModeDeletedFolderFallsBackToHome],
  ["work-compact-replaces-earlier-turns", testWorkModeCompactReplacesEarlierTurns],
  ["work-slash-menu-lists-harness-commands", testWorkSlashMenuListsHarnessCommands],
  ["work-slash-command-runs-in-the-harness", testWorkSlashCommandRunsInTheHarness],
  ["work-sessions-saved-and-reopened", testWorkSessionsAreSavedAndReopened],
  ["work-long-session-draws-only-what-changed", testWorkLongSessionDrawsOnlyWhatChanged],
  ["work-native-harness-history", testWorkNativeHarnessHistory],
  ["work-session-duplicates", testWorkSessionDuplicatesAreExpandable],
  ["work-stable-conversation-id", testWorkRunCarriesItsStableConversationId],
  ["work-linked-harness-history", testWorkLinkedHarnessSessionsStayAccessible],
  ["work-generation-speed-counter", testWorkGenerationSpeedCounter],
  ["work-tool-profiles-limit-a-run", testWorkToolProfilesLimitWhatARunCanUse],
  ["work-profiles-discovery-recovery", testWorkProfilesRecoverFromDiscoveryFailure],
  ["work-profiles-stale-discovery", testWorkProfilesIgnoreClosedDiscovery],
  ["work-agent-install-flow", testWorkAgentInstallFlow],
  ["work-agent-install-cancel", testWorkAgentInstallCancelKeepsSelection],
  ["work-agent-install-beside-own", testWorkOffersManagedCopyBesideOwnOpenCode],
  ["system-agents-panel", testSystemAgentsPanel],
  ["system-work-setting", testSystemWorkSetting],
  ["system-agents-off-without-experimental", testSystemAgentsOffWithoutExperimental],
  ["unreadable-attachments-blocked-and-visible", testUnreadableAttachmentsBlockedAndVisible],
  ["chat-hides-embedding-and-reranker-models", testChatHidesEmbeddingAndRerankerModels],
  ["work-warns-on-model-without-tool-support", testWorkWarnsOnModelWithoutToolSupport],
  ["pg28-work-approval-retry-and-delete-confirm", testPg28WorkApprovalRetryAndDeleteConfirm],
  ["interrupted-download-resume-and-delete", testInterruptedDownloadResumeAndDelete],
  ["c10-reload-mid-answer-recovers", testReloadMidAnswerRecovers],
  ["c10-switch-models-and-chat", testSwitchModelsAndChat],
  ["c10-setting-sticks-after-reload", testSettingSticksAfterReload],
  ["c10-chat-engine-error-clear-message", testChatEngineErrorClearMessage],
  ["think-switch-adapts-to-model", testThinkSwitchAdaptsToModel],
  ["chat-failed-read-keeps-messages-and-retries", testChatFailedReadKeepsMessagesAndRetries],
  ["chat-two-tabs-and-rename-versioning", testChatTwoTabsAndRenameVersioning],
  ["chat-reload-keeps-open-chat-and-partial", testChatReloadKeepsOpenChatAndPartial],
  ["chat-titles-no-empties-and-new-folder", testChatTitlesNoEmptiesAndNewFolder],
  ["chat-history-shows-all-and-restores-model", testChatHistoryShowsAllAndRestoresModel],
];

// ---------------------------------------------------------------------------
// Runner
// ---------------------------------------------------------------------------

function parseFilter(argv) {
  const idx = argv.indexOf("--only");
  if (idx === -1 || idx + 1 >= argv.length) return null;
  return argv[idx + 1];
}

async function main() {
  const filter = parseFilter(process.argv);
  if (filter && !TESTS.some(([name]) => name.includes(filter))) {
    console.error(`Unknown test filter: ${filter}`);
    process.exitCode = 1;
    return;
  }
  const { server, port } = await startStaticServer();
  const origin = `http://127.0.0.1:${port}`;
  const launchOptions = { headless: true, args: ["--no-sandbox", "--disable-dev-shm-usage"] };
  let browser;
  const results = [];
  try {
    browser = await chromium.launch({ ...launchOptions, channel: "chrome" }).catch(() =>
      chromium.launch(launchOptions)
    );
    for (const [name, fn] of TESTS) {
      if (filter && !name.includes(filter)) continue;
      const context = await browser.newContext();
      await installApiMocks(context);
      const page = await context.newPage();
      page.setDefaultTimeout(5000);
      // Chromium cold navigation can outlast interaction waits on busy hosts.
      page.setDefaultNavigationTimeout(30000);
      const pageErrors = [];
      page.on("pageerror", error => pageErrors.push(error.message));
      recordSessionTokenCalls(page);
      const started = Date.now();
      try {
        await fn({ page, origin });
        if (pageErrors.length) throw new Error(pageErrors.join("; "));
        results.push({ name, ok: true, ms: Date.now() - started });
        console.log(`ok   ${name} (${Date.now() - started}ms)`);
      } catch (err) {
        results.push({ name, ok: false, ms: Date.now() - started, error: String(err && err.message || err) });
        console.error(`FAIL ${name}: ${err && err.message ? err.message : err}`);
      } finally {
        await context.close().catch(() => {});
      }
    }
  } catch (err) {
    console.error(`fatal: ${err && err.message ? err.message : err}`);
    process.exitCode = 1;
  } finally {
    if (browser) await browser.close().catch(() => {});
    server.close();
  }
  const failed = results.filter((r) => !r.ok);
  console.log(`\n${results.length - failed.length}/${results.length} passed`);
  if (failed.length) process.exitCode = 1;
}

main();
