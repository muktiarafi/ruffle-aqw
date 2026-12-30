package {
    import flash.display.MovieClip;

    // Six frames, with a `Clip` named "child" on all of them.
    public class ClipParent extends MovieClip {
        public var child:Clip;
        public var log:Array = [];
        public var childLog:Array = [];

        public function ClipParent() {
            addFrameScript(0, frame1);
        }

        private function frame1():void {
            throw new Error("parent throws");
        }
    }
}
