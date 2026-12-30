package {
    import flash.display.MovieClip;

    // Six frames.
    public class Clip extends MovieClip {
        public var mode:String;
        public var log:Array = [];
        // Another clip, for a script that moves it.
        public var other:MovieClip;
        private var visits:int = 0;

        public function Clip() {
            addFrameScript(0, frame1, 2, frame3);
        }

        private function frame1():void {
            visits++;
            switch (mode) {
                case "throw":
                case "throw, played later":
                case "throw, played by the error's listener":
                    if (visits == 1) {
                        throw new Error(mode);
                    }
                    break;
                case "caught":
                    try {
                        throw new Error(mode);
                    } catch (e:Error) {
                    }
                    break;
                case "null reference":
                    var nothing:MovieClip = null;
                    nothing.stop();
                    break;
                case "bad label":
                    gotoAndStop("no such label");
                    break;
                case "play then throw":
                    play();
                    throw new Error(mode);
                case "stop then throw":
                    stop();
                    throw new Error(mode);
                case "throw on the second visit":
                    if (visits == 2) {
                        throw new Error(mode);
                    }
                    break;
                case "gotoAndStop(4) then throw":
                    gotoAndStop(4);
                    throw new Error(mode);
                case "gotoAndPlay(1) then throw":
                    if (visits == 1) {
                        gotoAndPlay(1);
                        throw new Error(mode);
                    }
                    break;
                case "nextFrame then throw":
                    nextFrame();
                    throw new Error(mode);
                case "goto and stop, another clip's goto, then throw":
                    gotoAndStop(5);
                    other.gotoAndStop(3);
                    throw new Error(mode);
                case "goto here, stop, play, then throw":
                    gotoAndPlay(1);
                    stop();
                    play();
                    throw new Error(mode);
                case "goto here, stop, then throw":
                    gotoAndPlay(1);
                    stop();
                    throw new Error(mode);
                case "throw at a goto's frame":
                    stop();
                    break;
            }
        }

        private function frame3():void {
            if (mode == "goto, another clip's goto, then throw") {
                gotoAndPlay(5);
                other.gotoAndStop(2);
                throw new Error(mode);
            }
            if (mode == "gotoAndPlay(5) then throw") {
                gotoAndPlay(5);
                throw new Error(mode);
            }
            if (mode == "throw at frame 3" || mode == "throw at a goto's frame") {
                throw new Error(mode);
            }
        }
    }
}
