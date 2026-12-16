// Shared by the legacy and tactical bridges. Preserve the first-choice policy.
// A rejected request leaves a pending offer in place, so never retry it on Ready.
export function resolveReadyChoices(match, ps) {
  for (let i = 0; i < 8 && !ps.ready; i++) {
    const view = ps.privateView();
    let intent;
    if (view.personalChoice) {
      intent = { t: 'g.choice', idx: 0, choiceId: view.personalChoice.id };
    } else if (view.commandDraft) {
      intent = { t: 'g.commandChoice', choiceId: view.commandDraft.id, idx: 0 };
    } else {
      const slots = view.shop?.rewardOffer?.slots;
      const idx = slots?.findIndex(s => s && !s.sold) ?? -1;
      if (idx < 0) break;
      const slot = slots[idx];
      if (ps.handSlot(slot.kind) < 0 || (slot.price || 0) > ps.funds) break;
      intent = { t: 'g.reward', idx };
    }
    if (!match.handle(ps.playerId, intent)?.ok) break;
  }
}
