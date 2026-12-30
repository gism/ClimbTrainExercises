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

// Two shapes of the man and the woman: 'muscular' shows every muscle, 'neutral' is a plain, less muscular body.
// Both move with the same clips. Call it before `show`; it changes the body from the next `show` on.
const PLAIN = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAIAAAAmkwkpAAAAFElEQVR42mN88+YNAwwwMSAB3BwAi0wCzCXuH0IAAAAASUVORK5CYII='
export function setBody(player, shape) {
  const library = player.library, original = (library.original ??= { rig: library.rig, skin: library.skin })
  const neutral = shape === 'neutral'
  library.rig = neutral ? (name) => original.rig.call(library, 'soft-' + name) : original.rig
  library.skin = neutral ? () => PLAIN : original.skin
  for (const texture of player.skins.values()) texture.then((t) => t.dispose(), () => {})
  player.skins.clear()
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
