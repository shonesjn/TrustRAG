const COLORS = {
  answer: { bg: "rgba(34, 197, 94, 0.16)", fg: "#4ade80", label: "ANSWER" },
  retrieve_again: { bg: "rgba(59, 130, 246, 0.16)", fg: "#60a5fa", label: "RETRIEVE AGAIN" },
  abstain: { bg: "rgba(245, 158, 11, 0.16)", fg: "#fbbf24", label: "ABSTAIN" },
  conflict: { bg: "rgba(239, 68, 68, 0.16)", fg: "#f87171", label: "CONFLICT" }
};

export default function DecisionBadge({ decision }) {
  const style = COLORS[decision] || {
    bg: "rgba(148, 163, 184, 0.16)",
    fg: "#cbd5e1",
    label: decision || "BASELINE"
  };

  return (
    <span className="badge" style={{ background: style.bg, color: style.fg }}>
      {style.label}
    </span>
  );
}
