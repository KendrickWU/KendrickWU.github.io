export const pressCSS=`
:root{color-scheme:light;--font:"Songti SC","STSong","Hiragino Mincho ProN","Noto Serif CJK SC","SimSun",serif;--foot:system-ui,"PingFang SC",sans-serif;--dark:#222e33;--brown:#936343;--ed:#eae2d1}
*{box-sizing:border-box}
html{background:#172329;color:var(--dark);scroll-snap-type:y proximity}
body{margin:0;font:18px/1.82 var(--font)}
article{isolation:isolate;position:relative;scroll-snap-align:start;width:min(96%,1050px);margin:2vh auto;min-height:min(calc(96vw * 1.419),96vh);padding:clamp(24px,7.1vw,88px);background:#f5f1e7;display:flex;flex-direction:column;justify-content:flex-start;gap:24px}
h1,h2,p,figure,figcaption,small,nav,footer{margin:0;padding:0;font-weight:400}
h1{font-size:clamp(33px,6vw,88px);line-height:1.32;letter-spacing:.12em}
h2{font-size:clamp(23px,3.6vw,49px);line-height:1.36;letter-spacing:.095em}
header,nav,footer{display:flex;gap:22px;justify-content:space-between;align-items:baseline}
header,small,nav,footer{font:14px/1.85 var(--foot);color:#526064;letter-spacing:.074em}
a{color:inherit;text-decoration-thickness:1px;text-underline-offset:4px}
nav a{display:inline-flex;min-height:46px;align-items:center}
.photo header{border-bottom:1px solid #a49e924d;padding-bottom:13px}
.photo figure{display:grid;place-items:center;position:relative;flex:1}
.photo img{display:block;max-width:100%;height:auto;width:auto;max-height:min(66vh,952px);object-fit:contain}
.photo p{font-family:var(--font);font-size:clamp(17px,2.2vw,29px);white-space:pre-wrap;word-break:break-word;overflow-wrap:anywhere;letter-spacing:.065em}
.photo footer,.negative footer{border-top:1px solid #52453133;padding-top:18px;align-items:start;gap:8px}
footer span:last-child{white-space:nowrap}
.jacket{background:#172734;color:#e6c38d;padding:clamp(17px,5vw,48px);align-items:center;justify-content:center;gap:14px}
.linen{position:relative;width:min(96%,660px,56vh);aspect-ratio:3/4;outline:1px solid #e8c58b75;outline-offset:-2px}
.linen h1{position:absolute;right:10%;top:11%;font-size:clamp(27px,min(6vw,5.7vh),78px);writing-mode:vertical-rl;letter-spacing:.19em}
.linen p{position:absolute;right:30%;top:11%;writing-mode:vertical-rl;letter-spacing:.18em;font-size:clamp(12px,min(2vw,1.9vh),22px)}
.linen .path{position:absolute;bottom:18%;height:21%;left:16%;width:71%;stroke:currentColor;fill:none;stroke-width:2;stroke-linejoin:round}
.linen .needle{position:absolute;left:var(--pin-x);top:var(--pin-y);width:6px;height:6px;transform:translate(-50%,-50%);background:#fff1c1;border:1px solid #ab8d58;border-radius:50%;box-shadow:0 0 16px #eca842b3}
.linen .number{position:absolute;bottom:5%;left:10%;right:10%;font:italic 14px/1 Georgia,serif;letter-spacing:.1em;display:flex;justify-content:space-between}
.jacket :is(small,nav){color:#e4d6bc;text-align:center}
.negative{background:#ebebe3}
.negative .blind{display:grid;place-content:center;min-height:58vh;flex:auto;border:1px solid #7e786624;box-shadow:inset 0 1px 7px #090e1106}
.colophon{justify-content:center;gap:2.58em}
.colophon p{font-size:.95em;line-height:2.07;letter-spacing:.061em}
.colophon nav{margin-top:3vh}
@page{size:A5 portrait;margin:0}
@media print{
 html,body{margin:0;background:white;font-size:11pt;color:#192a2e}
 article{width:148mm;height:209.7mm;min-height:0;margin:0;gap:4.2mm;padding:13.5mm 13mm;background:white!important;page-break-after:always;break-after:page;break-inside:avoid;page-break-inside:avoid}
 article:last-child{page-break-after:auto;break-after:auto}
 .jacket{padding:10mm 9mm;color:#27363b;gap:6mm}
 .jacket :is(small,nav){color:#4d5a5e}
 .linen{width:123mm;height:164mm;outline-color:#b19a72}
 .linen h1{font-size:30pt}.linen p{font-size:10.5pt}
 .linen .needle{box-shadow:none;background:transparent;border:1.1pt solid #6c5541}
 .linen .number{font-size:9pt}
 h2{font-size:16pt}
 nav{display:none}
 header,small,footer{font-size:8pt;line-height:1.65}
 .photo header{padding-bottom:3mm}
 .photo img{max-height:111mm;max-width:121mm}
 .photo p{font-size:10.5pt;line-height:1.57;white-space:normal}
 .photo footer,.negative footer{padding-top:3mm}
 .negative .blind{min-height:0;box-shadow:none}
 .colophon{gap:10mm}.colophon p{font-size:9.5pt}
}
`
