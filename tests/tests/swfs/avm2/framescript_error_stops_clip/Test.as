package {
    import flash.display.MovieClip;
    import flash.events.Event;
    import flash.events.UncaughtErrorEvent;

    // A clip whose frame script throws an error nobody catches stops on that frame, unless the
    // script also asked for a goto, which still happens.
    public class Test extends MovieClip {
        private var clips:Array = [];
        private var parentClip:ClipParent;
        private var ticks:int = 0;

        public function Test() {
            var other:Clip = new Clip();
            addChild(other);
            var modes:Array = ["nothing", "throw", "caught", "null reference",
                    "bad label", "play then throw", "stop then throw", "throw at frame 3",
                    "throw on the second visit", "gotoAndPlay(5) then throw",
                    "gotoAndStop(4) then throw", "gotoAndPlay(1) then throw", "nextFrame then throw",
                    "throw, played later", "throw at a goto's frame",
                    "goto, another clip's goto, then throw",
                    "goto and stop, another clip's goto, then throw",
                    "goto here, stop, play, then throw", "goto here, stop, then throw",
                    "throw, played by the error's listener"];
            if ("uncaughtErrorEvents" in loaderInfo) {
                loaderInfo.uncaughtErrorEvents.addEventListener(
                        UncaughtErrorEvent.UNCAUGHT_ERROR, onUncaughtError);
            }
            for each (var mode:String in modes) {
                var clip:Clip = new Clip();
                clip.mode = mode;
                clip.other = other;
                clips.push(clip);
                addChild(clip);
            }
            // The parent's script throws: its child plays on.
            parentClip = new ClipParent();
            addChild(parentClip);
            addEventListener(Event.ENTER_FRAME, onEnterFrame);
        }

        private function onUncaughtError(event:UncaughtErrorEvent):void {
            if (event.error is Error && event.error.message == "throw, played by the error's listener") {
                clips[19].play();
            }
        }

        public function results():String {
            var lines:Array = [];
            for each (var clip:Clip in clips) {
                // Ruffle shows SWF 9 no `uncaughtErrorEvents`, which Flash Player 10.1 added.
                if (clip == clips[19] && loaderInfo.swfVersion < 10) {
                    continue;
                }
                lines.push(clip.mode + ": " + clip.log.join(" "));
            }
            lines.push("parent throws: " + parentClip.log.join(" "));
            // (Not its frames: they depend on when the SWF was loaded.)
            lines.push("its child plays: " + (parentClip.childLog[0] != parentClip.childLog[1]));
            return lines.join("\n");
        }

        private function onEnterFrame(event:Event):void {
            ticks++;
            if (ticks == 6) {
                clips[13].play();
            }
            if (ticks == 4) {
                clips[14].gotoAndPlay(3);
            }
            for each (var clip:Clip in clips) {
                clip.log.push(clip.currentFrame);
            }
            parentClip.log.push(parentClip.currentFrame);
            parentClip.childLog.push(parentClip.child.currentFrame);
            if (ticks == 14) {
                removeEventListener(Event.ENTER_FRAME, onEnterFrame);
                trace(results());
            }
        }
    }
}
