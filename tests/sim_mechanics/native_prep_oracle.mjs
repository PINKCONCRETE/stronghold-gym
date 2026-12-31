// Offline cross-check only. Run the upstream code independently from the Rust player.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {getVersionData, setData} from '../../third_party/stronghold-protocol/server/data.js'
import {rememberOfficialBounds} from '../../third_party/stronghold-protocol/shared/plugins/officialBounds.js'
import {rev} from '../../scripts/v7/catalog_source.mjs'

const version = 'act3autochess@V3_1_1'
const data = getVersionData(version, {log: {}})
setData(data)
rememberOfficialBounds(data)
const {encodeTacticalObservation, recordTacticalMove} = await import('../../src/ash_sim/node_worker/tactical_encoding.mjs')
const {Match} = await import('../../third_party/stronghold-protocol/server/match/Match.js')
const {VirtualScheduler} = await import('../../third_party/stronghold-protocol/server/match/scheduler.js')
const {Battle} = await import('../../third_party/stronghold-protocol/server/sim/Battle.js')
const {DataSource} = await import('../../third_party/stronghold-protocol/server/sim/simdata.js')
const {SNAPSHOT_EVERY} = await import('../../third_party/stronghold-protocol/server/sim/constants.js')

function battle(input) {
  const b = new Battle({...input, data: new DataSource(data, null), logger: {}})
  while (!b.finished) {
    b.step()
    if (b.tickCount % SNAPSHOT_EVERY === 0 || b.finished) b.drainEvents()
  }
  return {ticks: b.tickCount, rng: b.rng.state(), result: b.result()}
}

function opening({seed, bands, actions = [], nextPrep = false, roundTwo = [], checkNextWire = false, checkPrepEnd = false, viewsOnly = false}) {
  const scheduler = new VirtualScheduler()
  const modeId = 'mode_multi_abyss'
  const seats = bands.map((_, seat) => ({
    seat, playerId: 'p_'+seat, name: 'P'+seat, isBot: false, connected: true,
  }))
  const match = new Match({
    mode: 'coop', difficulty: data.config.modes[modeId].difficulty, modeId, version, seats,
    seed, data, log: {}, scheduler, clientCombat: false, botRehearsal: 0,
    battleContent: 'full', send: () => true, broadcast: () => {}, onEnd: () => {},
  })
  function submit(pid, action) {
    const response = match.handle(pid, action)
    assert.ok(response.ok, JSON.stringify({pid, seed, action, response}))
  }
  match.start()
  for (const p of match.order) submit(p.playerId, {t:'g.infoReady', setupRevision:match.setupRevision})
  for (let i=0; match.phase !== 'PREP'; i++) {
    assert.ok(i < 150)
    if (match.phase === 'BAND_DRAFT' && match.draftTurn()) {
      const pid = match.draftTurn()
      submit(pid, {t:'g.band', bandId:bands[match.players.get(pid).seat]})
    } else if (match.phase === 'CUSTOM_CHECK' && match.order.some(p=>p.diyBring == null)) {
      for (const p of match.order) {
        if (p.diyBring == null) submit(p.playerId, {t:'g.diyBring', slots:[]})
      }
    } else assert.ok(scheduler.runNext())
  }
  const view = seat => {
    const p = match.order[seat]
    const {shop, lp, funds, board, hand, temp} = p.privateView()
    const piece = x => x && [x.uid, x.id, x.poolCopies]
    const visible = x => x && [x.uid, x.id, x.kind, x.items.map(i => [i.uid,i.id])]
    return {
      seat, lp, funds, slots: shop.slots, hand: p.hand.map(piece),
      gained: p.round.gainedChess, stage: match.stageId, incomeTotal:p.stats.fundsGained,
      rngMeta:match.rngMeta.state(), layers:{...p.layers},
      pieceRounds:Object.fromEntries([...p.board.values(),...p.hand].filter(x=>x?.meta?.round)
        .map(x=>[x.uid, structuredClone(x.meta.round)])),
      pending:p.pendingFunds, upgradePrice:shop.upgradePrice,
      cost:p.command?.records?.[p.command.currentEffectId]?.currentCost,
      discount:p.counters['command:discount'] ?? 0,
      income:p.counters['band:mlynar'] ?? 0, incomeRound:p.counters['band:mlynar:r'] ?? 0,
      reward: shop.rewardOffer, freeRefreshes: shop.freeRefreshes, merges: p.stats.merges, purchases: p.stats.buys,
      promotions: p.round['command:promote'] ?? 0, rngShop: match.rngShop.state(),
      visible: {
        bench: hand.map(visible), items: temp.map(visible),
        board: board.map(x=>[...visible(x), x.row, x.col, x.dir]).sort((a,b)=>a[0]-b[0]),
      },
    }
  }
  const initial = match.order.map(p => view(p.seat))
  const before = [...match.pool.entries].map(([id, entry]) => [id, entry.left])
  const after = actions.map(([seat, action]) => {
    submit(match.order[seat].playerId, action)
    return view(seat)
  })
  const result = {initial, before, after}
  if (checkPrepEnd) {
    for (let i=0; match.phase === 'PREP'; i++) assert.ok(i < 5000 && scheduler.runNext())
    assert.equal(match.round, 1)
    result.activeLayers = match.order.map(p=>Object.fromEntries(
      Object.entries(p.bonds).filter(([,b])=>b.active).map(([id,b])=>[id,b.layers])
    ))
  }
  if (nextPrep) {
    for (let i=0; match.round !== 2 || match.phase !== 'PREP'; i++) {
      assert.ok(i < 50000 && scheduler.runNext(), 'expected normal R2 preparation')
    }
    result.next = match.order.map(p => view(p.seat))
    result.stock = [...match.pool.entries].map(([id, entry]) => [id, entry.left])
    const context = {currentModeCfg:{teammate_visibility:'visible'},idBuckets:new Map()}
    for (const k of ['prepStepsBySeat','commandBlockedStateBySeat','bandMaskOverrideBySeat',
      'freezeBlockedShopBySeat','moveCountBySeat','visitedTilesBySeat','selfRotatedBySeat']) context[k]=new Map()
    if (checkNextWire) {
      result.nextWire = encodeTacticalObservation(match.order[0].playerId,'prep',match,context).binBuf.toString('base64')
    }
    result.roundTwo = roundTwo.map(([seat, action]) => {
      const pid = match.order[seat].playerId
      if (viewsOnly) {
        submit(pid, action)
        return {...view(seat), stock:[...match.pool.entries].map(([id, entry]) => [id, entry.left])}
      }
      if (action.t === 'g.move') {
        const prev = match.order[seat].privateView().board.find(x=>x.uid===action.uid)
        assert.equal(action.to.area,'board')
        recordTacticalMove(context,pid,action.uid,prev ? [prev.row,prev.col] : null,[action.to.row,action.to.col])
      }
      submit(pid, action)
      context.prepStepsBySeat.set(pid,(context.prepStepsBySeat.get(pid) || 0)+1)
      const wire = encodeTacticalObservation(pid,'prep',match,context).binBuf.toString('base64')
      return {...view(seat), wire, stock:[...match.pool.entries].map(([id, entry]) => [id, entry.left])}
    })
  }
  match.dispose()
  return result
}

const {cases = [], fields = []} = JSON.parse(readFileSync(0, 'utf8'))
console.log(JSON.stringify({rev, cases: cases.map(opening), fields: fields.map(battle)}))
