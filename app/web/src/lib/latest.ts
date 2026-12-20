/**
 * Monotonic token gating async results: only the newest request may land.
 * Use for fetch effects whose earlier response could arrive last.
 */
export class LatestGate {
  private seq = 0;

  next(): number {
    return ++this.seq;
  }

  isCurrent(token: number): boolean {
    return token === this.seq;
  }

  invalidate(): void {
    this.seq++;
  }
}
