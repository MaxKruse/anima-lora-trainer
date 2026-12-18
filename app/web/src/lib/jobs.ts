/** Use the newest sequence covered by either a poll snapshot or SSE. */
export function resumeSequence(snapshot: number, received: number): number {
  return Math.max(0, snapshot, received);
}

export function shouldApplyStreamEvent(sequence: number, lastSequence: number): boolean {
  return Number.isFinite(sequence) && sequence > lastSequence;
}

/** Manifest phases are zero-based; show the raw index and last index. */
export function phaseLabel(phase: number, phaseCount: number): string {
  return `phase ${phase}/${Math.max(0, phaseCount - 1)} (zero-based)`;
}
