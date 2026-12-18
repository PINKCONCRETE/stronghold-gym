// Both pinned referees expose the current skill draft to its owner but omit
// the corresponding g.commandChoice intents from aiDigest. Rebuild only the
// visible head of the queue, in card order. The template name (choiceId)
// cannot be used in place of the instance id expected by pickCommandDraft.
export function withCommandDraft(actions, draft) {
  if (!draft?.id || !draft.cards?.length) return actions;
  const choices = draft.cards.map((card, idx) => ({
    id: `${draft.id}.${idx}`,
    text: card.effectId,
    intent: { t: 'g.commandChoice', choiceId: draft.id, idx },
  }));
  // Keep mandatory choices in range even alongside a long optional offer.
  // A host already enumerating them must not leave duplicate or stale slots.
  return choices.concat(actions.filter(a => a.intent?.t !== 'g.commandChoice'));
}

export function buildOptionIntents(kind, actions, limit) {
  if (kind === 'band') return actions.filter(a => a.intent?.t === 'g.band').slice(0, limit);
  if (kind === 'card') return actions.filter(a => a.intent?.t === 'g.choice').slice(0, limit);
  return actions.filter(a => {
    const t = a.intent?.t;
    return t === 'g.reward' || t === 'g.choice' || t === 'g.offer' || t === 'g.commandChoice';
  }).slice(0, limit);
}

export function optionCard(kind, pub, own, intent) {
  if (intent.t === 'g.commandChoice') return own.commandDraft?.cards?.[intent.idx];
  if (intent.t !== 'g.choice') return undefined;
  if (kind === 'card') return pub.sp?.cards?.find(c => c.idx === intent.idx);
  return own.personalChoice?.cards?.[intent.idx];
}
