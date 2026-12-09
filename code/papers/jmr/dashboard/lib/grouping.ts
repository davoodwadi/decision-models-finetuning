import type { RunCatalogEntry } from "./types.ts";

/**
 * Group runs by `run.group` and order the groups so the folder with the most recently updated run comes first.
 *
 * `recencyRuns` decides each group's recency (pass the full catalog so group order stays stable while filtering);
 * `visibleRuns` decides which runs are listed. Runs keep their incoming order inside a group, and groups with no
 * visible runs are dropped. `updatedAt` is an ISO-8601 UTC string, so string comparison is chronological.
 */
export function groupRunsByNewest(
  visibleRuns: RunCatalogEntry[],
  recencyRuns: RunCatalogEntry[],
): [string, RunCatalogEntry[]][] {
  const newestByGroup = new Map<string, string>();
  for (const run of recencyRuns) {
    const current = newestByGroup.get(run.group);
    if (current === undefined || run.updatedAt > current) {
      newestByGroup.set(run.group, run.updatedAt);
    }
  }

  const runsByGroup = new Map<string, RunCatalogEntry[]>();
  for (const run of visibleRuns) {
    const groupRuns = runsByGroup.get(run.group);
    if (groupRuns === undefined) {
      runsByGroup.set(run.group, [run]);
    } else {
      groupRuns.push(run);
    }
  }

  const groupNewest = (group: string): string => {
    const newest = newestByGroup.get(group);
    if (newest === undefined) {
      throw new Error(`Group "${group}" has visible runs but is missing from recencyRuns`);
    }
    return newest;
  };

  return Array.from(runsByGroup.entries()).sort(([groupA], [groupB]) => {
    const byRecency = groupNewest(groupB).localeCompare(groupNewest(groupA));
    return byRecency !== 0 ? byRecency : groupA.localeCompare(groupB);
  });
}
