// Small helper between the Climbasics exercises and the TalktoFit player.
import { ExercisePlayer } from './exercise-player.js'

export async function loadExercises(url = './exercise-animations.json') {
  const { groups, exercises, workbook } = await (await fetch(url, { cache: 'no-cache' })).json() // always the newest list
  return { groups, exercises, workbook, byId: new Map(exercises.filter((e) => e._id).map((e) => [e._id, e])) }
}

const holds = new WeakMap() // players that show a mistake: the frames to stay in

export function createPlayer(canvas, options = {}) {
  const player = new ExercisePlayer(canvas, {
    data: './data',
    ...options,
    onFrame(frame) {
      const hold = holds.get(player)
      if (hold && frame > hold[1]) player.seek(hold[0])
      options.onFrame?.(frame)
    },
  })
  return player
}

// Show a mistake of the clip, or null for the good form. Clips with a way in and out
// (`hold` in exercise-animations.json) stay in the part where the mistake can be seen.
export function showMistake(player, animation, mistake) {
  const hold = mistake && animation.hold
  if (hold) {
    holds.set(player, hold)
    if (player.frame < hold[0] || player.frame > hold[1]) player.seek(hold[0])
  } else holds.delete(player)
  player.compare(mistake)
}

// `which` picks one of several clips. Returns false if the exercise has none.
export async function show(player, exercise, sex = 'male', which = 0) {
  const animation = exercise.animations[which]
  if (!animation) return false
  holds.delete(player)
  player.play()
  const ready = await player.load(animation.clip, sex, animation.muscles.map((m) => m.share))
  if (!ready) return false // another exercise was chosen in the meantime
  if (exercise.holdFrame != null) {
    player.pause()
    player.seek(exercise.holdFrame) // lock-offs: stay at the top
    requestAnimationFrame(() => player.pause()) // draws once more, for browsers that skip the first frame
  }
  return true
}
