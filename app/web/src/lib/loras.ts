import type { Lora } from "../api";

export interface LoraGroup {
  key: string;
  final: Lora | null;
  checkpoints: Lora[];
}

/** Checkpoints are named <run>-stepNNNNNNNN by the trainer. */
export function loraRunKey(lora: Lora): string {
  return lora.name.replace(/\.safetensors$/, "").replace(/-step\d+$/, "");
}

/** Group each checkpoint once, under its final run or a checkpoint-only run. */
export function groupLoras(loras: Lora[]): LoraGroup[] {
  const finals = loras.filter((lora) => !lora.is_checkpoint);
  const checkpoints = loras.filter((lora) => lora.is_checkpoint);
  const used = new Set<Lora>();
  const groups: LoraGroup[] = finals.map((final) => {
    const key = loraRunKey(final);
    const matching = checkpoints.filter(
      (checkpoint) => !used.has(checkpoint) && loraRunKey(checkpoint) === key,
    );
    matching.forEach((checkpoint) => used.add(checkpoint));
    return { key, final, checkpoints: matching };
  });

  const checkpointGroups = new Map<string, LoraGroup>();
  for (const checkpoint of checkpoints) {
    if (used.has(checkpoint)) continue;
    const key = loraRunKey(checkpoint);
    let group = checkpointGroups.get(key);
    if (!group) {
      group = { key, final: null, checkpoints: [] };
      checkpointGroups.set(key, group);
      groups.push(group);
    }
    group.checkpoints.push(checkpoint);
    used.add(checkpoint);
  }
  return groups;
}
