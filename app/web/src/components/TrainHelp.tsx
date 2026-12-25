import {
  BATCH_SIZE_HELP_ROWS,
  FINISH_PASS_GUIDANCE,
} from "../lib/trainGuidance";

/** Visible training guide shown above the stage editor. */
export default function TrainHelp() {
  return (
    <details open className="notice-info">
      <summary className="cursor-pointer font-medium text-accent">
        Training guide - how to pick steps, learning rate and stages
      </summary>
      <div className="mt-2 space-y-2 text-fg">
        <p>Start with AdamW or Automagic3, then finish with Automagic5.</p>
        <ul className="list-inside list-disc space-y-1">
          <li>
            <strong>AdamW and AdamW8bit</strong>: the bread-and-butter base
            optimizers for Anima. Use learning rate 0.000075 x batch size (batch
            size 8 gives 0.0006). Anima learns well through the whole cycle, and
            cosine is the safest scheduler; the end-of-run annealing helps bring
            out detail.
          </li>
          <li>
            <strong>Automagic3</strong>: adapts the learning rate itself. It
            follows the same step and learning rate guidance; the scheduler
            choice (cosine or constant) does not matter because it
            auto-adjusts the learning rate.
          </li>
          <li>{FINISH_PASS_GUIDANCE}</li>
          <li>
            <strong>Steps</strong>: no more than 2000 steps at batch size 1,
            and no less than 600 steps at batch size 8 or higher. Between 600
            and 2000 is the usual range.
          </li>
          <li>
            <strong>Learning rate limits</strong>: never below 0.00001 and
            never above 0.001. The recommended learning rates are clamped to
            this range.
          </li>
        </ul>
        <p>
          <strong>Batch size by dataset size</strong>:
        </p>
        <table className="w-full text-left">
          <thead>
            <tr>
              <th className="font-medium">Images</th>
              <th className="font-medium">Batch size</th>
            </tr>
          </thead>
          <tbody>
            {BATCH_SIZE_HELP_ROWS.map((row) => (
              <tr key={row.range}>
                <td>{row.range}</td>
                <td>{row.choice}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p>
          <strong>Multi-stage plans</strong>: stages train the same LoRA in
          sequence. The weights always carry over. Optimizer state carries
          over when the optimizer type stays the same. An Automagic5 finishing
          pass is a real second stage: earlier stages save{" "}
          <code className="font-mono">out/&lt;Name&gt;_stageN.safetensors</code>{" "}
          (1-based N) and the final stage saves{" "}
          <code className="font-mono">out/&lt;Name&gt;.safetensors</code>, which
          is the finished LoRA.
        </p>
      </div>
    </details>
  );
}
