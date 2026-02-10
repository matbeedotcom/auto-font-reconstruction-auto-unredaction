import type { RedactionResult } from "../api/types";

interface Props {
  redactions: RedactionResult[];
  selectedIndex: number | null;
  onSelect: (index: number) => void;
  zoom: number;
  imageWidth: number;
  imageHeight: number;
}

export function RedactionOverlay({
  redactions,
  selectedIndex,
  onSelect,
  zoom,
  imageWidth,
  imageHeight,
}: Props) {
  return (
    <svg
      className="redaction-overlay"
      width={imageWidth}
      height={imageHeight}
      style={{ position: "absolute", top: 0, left: 0 }}
    >
      {redactions.map((r) => {
        const x = r.rect.x0 * zoom;
        const y = r.rect.y0 * zoom;
        const w = (r.rect.x1 - r.rect.x0) * zoom;
        const h = (r.rect.y1 - r.rect.y0) * zoom;
        const isSelected = selectedIndex === r.index;
        const hasArtifacts = r.has_artifacts;

        return (
          <g key={r.index} onClick={() => onSelect(r.index)} style={{ cursor: "pointer" }}>
            <rect
              x={x}
              y={y}
              width={w}
              height={h}
              fill={isSelected ? "rgba(59, 130, 246, 0.15)" : "transparent"}
              stroke={
                isSelected
                  ? "#3b82f6"
                  : hasArtifacts
                  ? "#f59e0b"
                  : "#9ca3af"
              }
              strokeWidth={isSelected ? 2.5 : 1.5}
              rx={1}
            />
            <text
              x={x + 2}
              y={y - 3}
              fontSize={10}
              fill={hasArtifacts ? "#f59e0b" : "#9ca3af"}
              fontFamily="monospace"
            >
              R{r.index}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
