import {mountSupper} from './supper.js'
import {mountRoll} from './roll.js'
import {mountPlatform} from './platform.js'
import {mountJuso} from './juso.js'
import {mountRiver} from './river.js'
import {mountNara} from './nara.js'
import {mountStars} from './night.js'
import {mountSnow} from './asahikawa.js'
const entry={stars:mountStars,snow:mountSnow,nara:mountNara,kamo:mountRiver,juso:mountJuso,supper:mountSupper,platform:mountPlatform,album:mountRoll}
export function readFolio(ctx){
 return entry[ctx.page.id](ctx)
}
