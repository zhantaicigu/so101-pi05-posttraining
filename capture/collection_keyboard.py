"""Add Enter as official exit_early event; preserve official arrow/Escape controls."""
class CombinedListener:
    def __init__(self, official, extra):
        self.official, self.extra = official, extra
    def stop(self):
        try:
            self.extra.stop()
        finally:
            self.official.stop()


def with_enter(original):
    def initialize():
        official, events = original()
        if official is None:
            return official, events
        from pynput import keyboard
        def press(key):
            if key == keyboard.Key.enter:
                print('回车：结束当前条，正在保存；请等待录制程序收尾。', flush=True)
                events['exit_early'] = True
        extra = keyboard.Listener(on_press=press)
        try:
            extra.start()
        except BaseException:
            official.stop()
            raise
        return CombinedListener(official, extra), events
    return initialize
