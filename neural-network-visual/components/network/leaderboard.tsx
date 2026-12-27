"use client";

import { useState } from "react";
import { X, Trophy, Star } from "lucide-react";
import useStore from "@/components/network/lib/store";
import { LeaderboardEntry } from "@/components/network/lib/store";
import { containsProfanity, isValidUsername, sanitizeUsername, USERNAME_MAX_LENGTH } from "@/components/network/lib/username";

const DATASET_LABELS: Record<string, string> = {
  xor: "XOR",
  iris: "Iris",
  auto_mpg: "Auto MPG",
  mnist: "MNIST",
};

const DATASET_ORDER = ["xor", "iris", "auto_mpg", "mnist"];

function formatScore(dataset: string, score: number): string {
  if (dataset === "xor") return `${score} epochs`;
  if (dataset === "auto_mpg") return score.toFixed(3);
  return `${score.toFixed(1)}%`;
}

function formatDate(ts: number): string {
  const d = new Date(ts * 1000);
  const now = Date.now();
  const diff = now - d.getTime();
  const days = Math.floor(diff / 86400000);
  if (days === 0) return "today";
  if (days === 1) return "yesterday";
  if (days < 7) return `${days}d ago`;
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

function SkeletonRow() {
  return (
    <tr>
      {[40, 80, 60, 50, 50].map((w, i) => (
        <td key={i} className="px-3 py-2">
          <div className="h-3 bg-gray-100 rounded animate-pulse" style={{ width: w }} />
        </td>
      ))}
    </tr>
  );
}

export default function LeaderboardPanel() {
  const {
    dataset,
    epoch,
    leaderboard,
    leaderboardMeta,
    leaderboardLoading,
    leaderboardSubmitting,
    submittableScore,
    xorEpochsTo100,
    fetchLeaderboard,
    submitLeaderboardScore,
    computeQualification,
    setLeaderboardOpen,
  } = useStore();

  const [activeTab, setActiveTab] = useState(dataset);
  const [username, setUsername] = useState("");
  const [submitted, setSubmitted] = useState<{ rank: number } | null>(null);
  const [submitError, setSubmitError] = useState("");

  const entries: LeaderboardEntry[] = leaderboard[activeTab] ?? [];

  const handleTabChange = (tab: string) => {
    setActiveTab(tab);
    setSubmitted(null);
    setSubmitError("");
    fetchLeaderboard(tab);
  };

  const isCurrentDataset = activeTab === dataset;
  const score = dataset === "xor" ? xorEpochsTo100 : submittableScore;

  const metricInfo: Record<string, { display: string; cap: number | null }> = {
    xor:      { display: "Fewest epochs to 100%", cap: null },
    iris:     { display: "Accuracy at epoch 100", cap: 100 },
    auto_mpg: { display: "MAE at epoch 200", cap: 200 },
    mnist:    { display: "Accuracy at epoch 300", cap: 300 },
  };

  // Server metadata wins when fetched; hardcoded rows are only the fallback
  // for an older/cached response missing the new fields.
  const meta = leaderboardMeta[activeTab];
  const metricDisplay = meta?.metricDisplay ?? metricInfo[activeTab]?.display ?? "";
  const epochCap = meta?.epochCap !== undefined ? meta.epochCap : (metricInfo[activeTab]?.cap ?? null);
  const higherIsBetter: boolean | null =
    typeof meta?.higherIsBetter === "boolean"
      ? meta.higherIsBetter
      : activeTab === "iris" || activeTab === "mnist"
        ? true
        : activeTab === "xor" || activeTab === "auto_mpg"
          ? false
          : null;
  const directionLabel =
    higherIsBetter === true ? "↑ higher wins" : higherIsBetter === false ? "↓ lower wins" : null;

  // A mid-run score is provisional — only a cap-epoch score can qualify.
  const atCap = epochCap === null || !isCurrentDataset || epoch >= epochCap;
  const { qualifies, rank: projectedRank } = isCurrentDataset && score !== null && atCap
    ? computeQualification()
    : { qualifies: false, rank: null };

  const handleSubmit = async () => {
    setSubmitError("");
    if (!isValidUsername(username)) {
      setSubmitError("Letters, digits, _ and - only (1–32 chars)");
      return;
    }
    if (containsProfanity(username)) {
      setSubmitError("That name isn't allowed — please pick a different one.");
      return;
    }
    const result = await submitLeaderboardScore(username.trim());
    if (result?.error) {
      setSubmitError(result.error);
    } else if (result?.accepted && result.rank !== null) {
      setSubmitted({ rank: result.rank });
    } else if (result && !result.accepted) {
      setSubmitError("Score didn't make the top 10 this time!");
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/30 p-4">
      <div className="bg-white rounded-2xl shadow-2xl w-full max-w-lg flex flex-col max-h-[90vh] overflow-hidden">
        {/* Header */}
        <div className="flex items-center justify-between px-5 py-4 border-b border-gray-100">
          <div className="flex items-center gap-2">
            <Trophy size={16} className="text-amber-500" />
            <span className="font-semibold text-gray-900 text-sm">Leaderboard</span>
          </div>
          <button
            onClick={() => setLeaderboardOpen(false)}
            aria-label="Close leaderboard"
            className="text-gray-500 hover:text-gray-600 transition-colors"
          >
            <X size={16} />
          </button>
        </div>

        {/* Dataset tabs */}
        <div className="flex gap-1 px-5 pt-3 pb-1">
          {DATASET_ORDER.map((ds) => (
            <button
              key={ds}
              onClick={() => handleTabChange(ds)}
              className={`px-3 py-1 rounded-full text-xs font-medium transition-colors ${
                activeTab === ds
                  ? "bg-gray-900 text-white"
                  : "bg-gray-100 text-gray-500 hover:bg-gray-200"
              }`}
            >
              {DATASET_LABELS[ds]}
            </button>
          ))}
        </div>

        {/* Metric subtitle */}
        <div className="px-5 pb-2 pt-1 flex items-center gap-2">
          <p className="text-[11px] text-gray-500">
            {metricDisplay}
            {directionLabel && <span className="ml-1 text-gray-500">· {directionLabel}</span>}
          </p>
          {epochCap !== null && (
            <span className="text-[11px] font-medium text-gray-500 bg-gray-100 rounded px-1.5 py-0.5 whitespace-nowrap">
              max {epochCap} epochs
            </span>
          )}
          {leaderboardLoading && entries.length > 0 && (
            <span role="status" aria-live="polite" className="text-[11px] text-gray-500 animate-pulse">
              Updating…
            </span>
          )}
        </div>

        {/* Table */}
        <div className="overflow-y-auto flex-1 px-2">
          <table className="w-full text-xs" aria-busy={leaderboardLoading && entries.length > 0}>
            <thead>
              <tr className="text-left text-gray-500 border-b border-gray-100">
                <th className="px-3 py-2 font-medium w-8">#</th>
                <th className="px-3 py-2 font-medium">Username</th>
                <th className="px-3 py-2 font-medium text-right">Score{directionLabel ? ` ${directionLabel}` : ""}</th>
                <th className="px-3 py-2 font-medium text-right">Epoch</th>
                <th className="px-3 py-2 font-medium text-right">Date</th>
              </tr>
            </thead>
            {/* Keep stale rows visible during a background refresh;
                skeletons only on initial load (empty cache). */}
            <tbody className={leaderboardLoading && entries.length > 0 ? "opacity-60 transition-opacity" : undefined}>
              {entries.length === 0 && leaderboardLoading ? (
                [1, 2, 3].map((i) => <SkeletonRow key={i} />)
              ) : entries.length === 0 ? (
                <tr>
                  <td colSpan={5} className="px-3 py-8 text-center text-gray-500 text-xs">
                    No entries yet — be the first!
                  </td>
                </tr>
              ) : (
                entries.map((entry) => (
                  <tr key={entry.rank} className="border-b border-gray-50 hover:bg-gray-50 transition-colors">
                    <td className="px-3 py-2 text-gray-500 font-mono">
                      {entry.rank === 1 ? (
                        <Star size={12} className="text-amber-400 fill-amber-400" />
                      ) : (
                        entry.rank
                      )}
                    </td>
                    <td className="px-3 py-2 font-medium text-gray-800">{sanitizeUsername(entry.username)}</td>
                    <td className="px-3 py-2 text-right font-mono text-gray-700">
                      {formatScore(activeTab, entry.score)}
                    </td>
                    <td className="px-3 py-2 text-right font-mono text-gray-500">@{entry.epoch}</td>
                    <td className="px-3 py-2 text-right text-gray-500">{formatDate(entry.submitted_at)}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

        {/* Submit section */}
        {isCurrentDataset && score !== null && !submitted && (
          <div className="border-t border-gray-100 px-5 py-4">
            {!atCap && epochCap !== null ? (
              <p className="text-[11px] text-gray-500 text-center">
                Provisional score ({formatScore(activeTab, score)}) — train to epoch {epochCap} to submit
                {epoch > 0 && <span> · at epoch {epoch} now, {epochCap - epoch} to go</span>}.
              </p>
            ) : qualifies ? (
              <div className="space-y-2">
                <div className="flex items-center gap-2">
                  <span className="text-xs font-semibold text-emerald-700">You qualify!</span>
                  <span className="text-xs text-gray-500">
                    Your score: <span className="font-mono font-medium">{formatScore(activeTab, score)}</span>
                    {projectedRank !== null && (
                      <span className="ml-1 text-gray-500">· Rank #{projectedRank}</span>
                    )}
                  </span>
                </div>
                <div className="flex gap-2">
                  <input
                    type="text"
                    maxLength={USERNAME_MAX_LENGTH}
                    placeholder="Enter username"
                    aria-label="Username"
                    value={username}
                    onChange={(e) => setUsername(e.target.value)}
                    onKeyDown={(e) => e.key === "Enter" && handleSubmit()}
                    className="flex-1 text-xs border border-gray-200 rounded-lg px-3 py-1.5 outline-none focus:ring-1 focus:ring-gray-400"
                  />
                  <button
                    onClick={handleSubmit}
                    disabled={leaderboardSubmitting || !username.trim()}
                    className="text-xs font-semibold bg-gray-900 text-white px-4 py-1.5 rounded-lg hover:bg-gray-700 disabled:opacity-50 transition-colors whitespace-nowrap"
                  >
                    {leaderboardSubmitting ? "…" : "Submit"}
                  </button>
                </div>
                <p className="text-[11px] sm:text-[10px] text-gray-500">One name per training session. Starting a new model requires a new name.</p>
                {submitError && <p role="alert" className="text-[11px] text-red-600">{submitError}</p>}
              </div>
            ) : (
              <p className="text-[11px] text-gray-500 text-center">
                Your score ({formatScore(activeTab, score)}) didn&apos;t make the top 10 this time.
              </p>
            )}
          </div>
        )}

        {/* Success state */}
        {submitted && (
          <div className="border-t border-gray-100 px-5 py-4 text-center">
            <p className="text-sm font-semibold text-emerald-700">
              🎉 You&apos;re ranked #{submitted.rank}!
            </p>
            <p className="text-xs text-gray-500 mt-0.5">Score submitted as &ldquo;{sanitizeUsername(username)}&rdquo;</p>
          </div>
        )}
      </div>
    </div>
  );
}
