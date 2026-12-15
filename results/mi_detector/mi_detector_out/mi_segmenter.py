"""MI segment rule: turns the P(MI) stream into MI events (no learning, no torch)."""
import numpy as np


class MISegmenter:
    """Rule (no learning) that turns the P(MI) stream into discrete MI events, each with a 4 s segment to classify.

    Feed one decision at a time: events = seg.update(t, p). t is the end time (s) of the 4 s window that p is for.

    States
        armed      : waiting; P >= on starts the dwell timer.
        dwell      : P must stay >= on for `dwell` s (P < on -> back to armed).
        peak       : (mode 'peak' only) keep following P for up to `max_wait` s or until P < off; the segment
                     is the 4 s window with the highest P seen. Mode 'onset' fires at the end of the dwell instead.
        refractory : after an event, ignore everything for `refractory` s, then wait until P < off (hysteresis)
                     before arming again. One MI attempt therefore gives one event.

    Optional smoothing: exponential moving average with time constant `smooth` s (0 = off).
    Event: {'t_fire': when the rule decides, 't_end'/'t_start': the segment [t_end - win, t_end],
            'p': P(MI) of that segment, 'state_dur': time spent above `on` before firing}."""
    DEFAULTS = dict(on=0.6, off=0.45, dwell=0.3, mode='peak', max_wait=1.5, refractory=3.0, smooth=0.0, win=4.0)

    def __init__(self, **params):
        self.params = {**self.DEFAULTS, **params}
        self.reset()

    def reset(self):
        self.state, self.ps, self.t_prev = 'armed', None, None
        self.t_above = self.best_t = self.best_p = self.deadline = self.until = None

    def set_params(self, **params):
        self.params.update(params)
        self.reset()

    def update(self, t, p):
        P = self.params
        if P['smooth'] > 0 and self.ps is not None:
            a = 1.0 - np.exp(-(t - self.t_prev) / P['smooth'])
            self.ps = self.ps + a * (p - self.ps)
        else:
            self.ps = p
        self.t_prev = t
        q, out = self.ps, []
        if self.state == 'refractory':
            if t >= self.until and q < P['off']:
                self.state = 'armed'
            else:
                return out
        if self.state == 'armed':
            if q >= P['on']:
                self.state, self.t_above = 'dwell', t
            else:
                return out
        if self.state == 'dwell':
            if q < P['on']:
                self.state = 'armed'
                return out
            if t - self.t_above + 1e-9 >= P['dwell']:
                if P['mode'] == 'onset':
                    return [self._fire(t, t, q)]
                self.state, self.best_t, self.best_p, self.deadline = 'peak', t, q, t + P['max_wait']
            return out
        if self.state == 'peak':
            if q > self.best_p:
                self.best_t, self.best_p = t, q
            if q < P['off'] or t + 1e-9 >= self.deadline:
                out.append(self._fire(t, self.best_t, self.best_p))
        return out

    def _fire(self, t, t_end, p):
        ev = {'t_fire': float(t), 't_end': float(t_end), 't_start': float(t_end - self.params['win']),
              'p': float(p), 'state_dur': float(t - self.t_above)}
        self.state, self.until = 'refractory', t + self.params['refractory']
        return ev
