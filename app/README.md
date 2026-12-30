# Climbasics animations

3D animations from [talktofit-3d-exercises](https://github.com/cihataykas/talktofit-3d-exercises), limited to the clips that Climbasics needs.

## Look at it

In this folder, run `npx serve` and open the address it shows. Opening `index.html` by double-click does not work, because browsers block local files.

## Files

| File | Use |
| --- | --- |
| `exercise-animations.json` | One entry per exercise: `_id`, display name, group, level and its animations |
| `page.js`, `page.css` | The list, filters and texts of `index.html`. `preview/` has a copy, made by `tools/workbook/update.py` |
| `climbasics-player.js` | `loadExercises`, `createPlayer` and `show` |
| `exercise-player.js` | The TalktoFit web player with three.js included |
| `player-source/` | The same player in TypeScript, if you bundle it yourself (needs `three`) |
| `data/` | Clips, bodies and equipment |
| `licenses/` | Have to be shipped with the app |

## Use it on the web

```js
import { loadExercises, createPlayer, show } from './climbasics-player.js'

const { byId } = await loadExercises()
const player = createPlayer(canvas)              // { data: 'https://your-server/data' } to change the folder
await show(player, byId.get(exercise._id), 'female')
```

`setBody(player, 'neutral')` before `show` changes to the less muscular man and woman, `setBody(player, 'muscular')` changes back.

Call `player.dispose()` when the screen closes.

## Fields to know

- `animationMatch`: `exact`, `close` (same movement, but the grip or equipment differs), `related` (an example only) or `none`. Show `note` for `close` and `related`, or users may copy the wrong grip.
- The list marks `close` and `related` as **3D?** in orange: available, but to be reviewed. After a review, set `animationMatch` to `exact`, or to `none` with empty `animations`.
- `holdFrame`: pause here. Used for the lock-offs. `show` does it for you.
- `hold`: first and last frame of the hang, for clips that also show the way in and out. Use `showMistake` instead of `player.compare`, so that a mistake stays in this part.
- `videoId`: YouTube id, or `null`. `sources`: `marc` (Sheet1) or `talktofit` (To add).
- `tag`, `description`, `shortDescription`, `notes`, `requirementTags`, `type`, `muscleGroups`: as in the workbook. `description` and `notes` can hold HTML.
- `_id` is `null` for exercises that are not in your database yet. Fill it in after the import.

## iPhone and Android

The repo has a Swift package (iOS 18 or newer) and an Android player (Android 12 or newer). Both read the same `data` folder. Steps are in the repo's README. In React Native or Flutter, the simplest way is this web player inside a web view.

## Licence

The players, clips and bodies are MIT (TalktoFit), the gym machines MIT (gym3d), three.js MIT. The shape of the neutral bodies comes from MakeHuman (CC0, no credit needed). Put the texts in `licenses/` on the licence page of your app. The TalktoFit name and logo are not included in the licence.
