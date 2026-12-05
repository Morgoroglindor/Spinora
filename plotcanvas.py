"""
plotcanvas.py - a matplotlib plot inside Qt with the viewer's mouse handling, the same on every plot:

    drag (left button)      zoom to the box               click (no drag)   on_click(x)  (e.g. move the lambda cursor)
    wheel                   zoom x around the mouse       Ctrl+wheel        zoom y
    right drag              pan                           double-click / F  whole range again, y automatic

The figure holds one or more panels stacked top to bottom on a shared x axis (layout(n)), like the PDA and MS
chromatograms of LC viewer: x zooms and pans move every panel, y only the panel under the mouse. A panel may carry a
right-hand axis (twin(ax)), which is styled with it and lets the mouse through to the panel.
"""
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PyQt6 import QtCore

import theme

DRAG_PX = 5                                                 # less movement than this is a click


class PlotCanvas(FigureCanvasQTAgg):
    def __init__(self, parent=None):
        self.fig = Figure(figsize=(7, 4), layout='constrained')
        super().__init__(self.fig)
        self.setParent(parent)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
        self.panels = []                                    # main axes, top to bottom
        self.twins = {}                                     # panel -> its right-hand axis
        self.layout(1)
        self.view = None                                    # {'x': xlim, 'y': {panel index: ylim}} or None = automatic
        self.on_click = None                                # callables set by the owner: on_click(x)
        self.on_click_xy = None                             # on_click_xy(panel index, x, y), called instead when set
        self.on_hover = None                                # on_hover(x, y)  (None, None outside)
        self.on_hover_xy = None                             # on_hover_xy(panel index or None, x, y)
        self.on_key = None                                  # on_key(key name): keys other than F
        self._history = []                                  # views before each box zoom (Backspace goes back)
        self.on_reset = None
        self.on_view_changed = None                         # after a mouse zoom / pan (the axis sliders follow)
        self.on_context = None                              # on_context(panel, x, y): a right click without a drag
        self.on_grab = None                                 # on_grab(panel, event) -> True: the press is taken (moving
        self.on_release = None                              #   an annotation); on_release(panel, event) when let go
        self.on_drag = None                                 # on_drag(event): the mouse moving while something is taken
        self.on_pre_click = None                            # on_pre_click(panel, x, y) -> True: the click is used up
        self.side = False                                   # the panels side by side (layout)
        self.on_wheel = None                                # on_wheel(panel, event) -> True: used, no zoom
        self.on_dblclick = None                             # on_dblclick(panel, event) -> True: used, no zoom reset
        self.on_outer_dblclick = None                       # on_outer_dblclick(event): double-click outside the plot box
        self.zoom_mode = 'xy'                               # 'x': drag a band across, 'y': up / down, 'xy': a box
        self.on_autoscale_y = None                          # on_autoscale_y(panel): fit y to the data in view (x mode)
        self._press = None                                  # (button, panel index, x px, y px, xdata, ydata, xlim, ylim)
        self._box = None
        for ev, fn in (('button_press_event', self._down), ('motion_notify_event', self._move),
                       ('button_release_event', self._up), ('scroll_event', self._wheel),
                       ('key_press_event', self._key)):
            self.mpl_connect(ev, fn)

    @property
    def ax(self):
        return self.panels[0]

    @property
    def ax2(self):
        """The first panel's right-hand axis, or None."""
        return self.twins.get(self.panels[0])

    @ax2.setter
    def ax2(self, value):
        if value is None:
            self.twins.pop(self.panels[0], None)
        else:
            self.twins[self.panels[0]] = value

    def layout(self, n, heights=None, side=False):
        """Clear the figure and make n panels on a shared x axis (top to bottom; side: left to right, heights then
        being their widths); returns them. A different number or arrangement of panels than before starts with
        automatic limits (the zoom is per panel)."""
        if n != len(self.panels) or side != self.side:
            self.view = None
        self.fig.clear()
        self.twins = {}
        self.side = side
        gs = (self.fig.add_gridspec(1, n, width_ratios=heights or [1] * n) if side else
              self.fig.add_gridspec(n, 1, height_ratios=heights or [1] * n))
        self.panels = []
        for i in range(n):
            ax = self.fig.add_subplot(gs[0, i] if side else gs[i, 0], sharex=self.panels[0] if self.panels else None)
            if i < n - 1 and not side:
                ax.tick_params(labelbottom=False)
            self.panels.append(ax)
        return self.panels

    def twin(self, ax):
        """The right-hand axis of panel ax (made on first use)."""
        if ax not in self.twins:
            self.twins[ax] = ax.twinx()
        return self.twins[ax]

    # -------------------------------------------------------------------------------------------- look
    def style(self):
        """Theme colours on the figure (call after drawing into the axes)."""
        T = theme.T
        self.fig.set_facecolor(T['fig_bg'])
        for ax in self.panels:
            ax.set_facecolor(T['fig_bg'])
            ax.grid(True, color=T['fig_grid'], lw=0.6)
            ax.set_axisbelow(True)
        for ax in self.panels + list(self.twins.values()):
            for s in ax.spines.values():
                s.set_color(T['fig_fg'])
            ax.tick_params(colors=T['fig_fg'], which='both')
            ax.xaxis.label.set_color(T['fig_fg']); ax.yaxis.label.set_color(T['fig_fg']); ax.title.set_color(T['fig_fg'])
            leg = ax.get_legend()
            if leg is not None:
                leg.get_frame().set_facecolor(T['fig_bg']); leg.get_frame().set_edgecolor(T['fig_grid'])
                for t in leg.get_texts():
                    t.set_color(T['fig_fg'])

    def apply_view(self):
        """After a redraw: keep the user's zoom, or let matplotlib fit the data."""
        if not self.view:
            return
        if self.view.get('x'):
            self.ax.set_xlim(self.view['x'])                # shared: every panel follows
        for i, yl in self.view.get('y', {}).items():
            if i < len(self.panels):
                self.panels[i].set_ylim(yl)

    def reset_view(self):
        self.view = None
        if self.on_reset:
            self.on_reset()

    def _remember(self, i=None):
        v = self.view or {'x': None, 'y': {}}
        v['x'] = self.ax.get_xlim()
        if i is not None:
            v['y'][i] = self.panels[i].get_ylim()
        self.view = v
        if self.on_view_changed:
            self.on_view_changed()

    def set_limits(self, x=None, y=None, panel=0):
        """Limits from outside (the axis sliders): x for every panel, y for one; kept like a mouse zoom, drawn at once
        without redrawing the data."""
        v = self.view or {'x': None, 'y': {}}
        if x is not None:
            x = sorted(x, reverse=self.ax.xaxis_inverted())  # a reversed axis (IR) stays reversed
            self.ax.set_xlim(x); v['x'] = tuple(x)
        if y is not None and panel < len(self.panels):
            self.panels[panel].set_ylim(y); v['y'][panel] = tuple(y)
        self.view = v
        self.draw_idle()

    def auto_y(self):
        """Forget the y zoom of every panel (x stays)."""
        if self.view:
            self.view['y'] = {}

    # -------------------------------------------------------------------------------------------- mouse
    def _in(self, e):
        """The panel index under the event (None outside), with e.xdata / e.ydata in that panel's units (also over its
        right-hand axis, which lies on top)."""
        ax = getattr(e.inaxes, '_parent_panel', e.inaxes)  # a picture on the plot belongs to its panel
        for p, t in self.twins.items():
            if ax is t:
                ax = p
        if ax is None or ax not in self.panels:
            e.xdata = e.ydata = None
            return None
        if ax is not e.inaxes:
            e.xdata, e.ydata = ax.transData.inverted().transform((e.x, e.y))
        return self.panels.index(ax)

    def _down(self, e):
        i = self._in(e)
        if i is None:
            if e.dblclick and self.on_outer_dblclick:
                self.on_outer_dblclick(e)
            return
        if e.dblclick:
            if not (self.on_dblclick and self.on_dblclick(i, e)):
                self.reset_view()
            return
        if self.on_grab and self.on_grab(i, e):
            self._grabbing = True
            return
        ax = self.panels[i]
        self._press = (e.button, i, e.x, e.y, e.xdata, e.ydata, ax.get_xlim(), ax.get_ylim())

    def _move(self, e):
        i = self._in(e)
        if self.on_hover:
            self.on_hover(e.xdata, e.ydata)
        if self.on_hover_xy:
            self.on_hover_xy(i, e.xdata, e.ydata)
        if getattr(self, '_grabbing', False):
            if self.on_drag:
                self.on_drag(e)
            return
        if not self._press:
            return
        btn, pi, px, py, x0, y0, xl, yl = self._press
        ax = self.panels[pi]
        if btn == 1 and i == pi and (abs(e.x - px) > DRAG_PX or abs(e.y - py) > DRAG_PX):
            if self._box is None:
                self._box = Rectangle((x0, y0), 0, 0, fill=True, alpha=0.12, lw=1, ls='--',
                                      ec=theme.T['fig_fg'], fc=theme.current_accent, zorder=10)
                ax.add_patch(self._box)
            ylo, yhi = sorted(ax.get_ylim()); xlo, xhi = sorted(ax.get_xlim())
            if self.zoom_mode == 'x':                       # a band from top to bottom
                self._box.set_bounds(min(x0, e.xdata), ylo, abs(e.xdata - x0), yhi - ylo)
            elif self.zoom_mode == 'y':                     # a band from side to side
                self._box.set_bounds(xlo, min(y0, e.ydata), xhi - xlo, abs(e.ydata - y0))
            else:
                self._box.set_bounds(min(x0, e.xdata), min(y0, e.ydata), abs(e.xdata - x0), abs(e.ydata - y0))
            self.draw_idle()
        elif btn == 3:                                      # pan: move the limits by the mouse travel (in data units)
            inv = ax.transData.inverted()
            (ax0, ay0), (ax1, ay1) = inv.transform((px, py)), inv.transform((e.x, e.y))
            dx, dy = ax1 - ax0, ay1 - ay0
            ax.set_xlim(xl[0] - dx, xl[1] - dx); ax.set_ylim(yl[0] - dy, yl[1] - dy)
            self._remember(pi)
            self.draw_idle()

    def _up(self, e):
        if getattr(self, '_grabbing', False):
            self._grabbing = False
            if self.on_release:
                self.on_release(self._in(e), e)
            return
        if not self._press:
            return
        btn, pi, px, py, x0, y0, *_ = self._press
        self._press = None
        if self._box is not None:
            x, y, w, h = self._box.get_x(), self._box.get_y(), self._box.get_width(), self._box.get_height()
            self._box.remove(); self._box = None
            if w > 0 and h > 0:
                ax = self.panels[pi]
                self._history.append((ax.get_xlim(), ax.get_ylim(), pi))
                if self.zoom_mode in ('x', 'xy'):
                    ax.set_xlim((x, x + w) if ax.get_xlim()[0] < ax.get_xlim()[1] else (x + w, x))
                if self.zoom_mode in ('y', 'xy'):
                    ax.set_ylim(y, y + h)
                elif self.on_autoscale_y:                   # horizontal zoom: the height follows the data in view
                    self.on_autoscale_y(pi)
                self._remember(pi)
            self.draw_idle()
        elif btn == 3 and abs(e.x - px) <= DRAG_PX and abs(e.y - py) <= DRAG_PX and x0 is not None:
            if self.on_context:
                self.on_context(pi, x0, y0)
        elif btn == 1 and abs(e.x - px) <= DRAG_PX and abs(e.y - py) <= DRAG_PX and x0 is not None:
            if self.on_pre_click and self.on_pre_click(pi, x0, y0):
                return
            if self.on_click_xy:
                self.on_click_xy(pi, x0, y0)
            elif self.on_click:
                self.on_click(x0)

    def _wheel(self, e):
        i = self._in(e)
        if i is None:
            return
        if self.on_wheel and self.on_wheel(i, e):
            return
        ax = self.panels[i]
        f = 0.8 if e.button == 'up' else 1.25
        ctrl = 'control' in (e.key or '') or 'ctrl' in (e.key or '')
        if ctrl or self.zoom_mode == 'y':
            lo, hi = ax.get_ylim(); c = e.ydata
            ax.set_ylim(c - (c - lo) * f, c + (hi - c) * f)
            self._remember(i)
        else:
            lo, hi = ax.get_xlim(); c = e.xdata
            ax.set_xlim(c - (c - lo) * f, c + (hi - c) * f)
            if self.zoom_mode == 'x' and self.on_autoscale_y:
                self.on_autoscale_y(i)
            self._remember(i if self.zoom_mode == 'x' else None)
        self.draw_idle()

    def zoom_back(self):
        """Back to the view before the last box / band zoom."""
        if not self._history:
            return False
        xl, yl, pi = self._history.pop()
        self.ax.set_xlim(xl)
        if pi < len(self.panels):
            self.panels[pi].set_ylim(yl)
        self._remember(pi if pi < len(self.panels) else None)
        self.draw_idle()
        return True

    def _key(self, e):
        if e.key in ('f', 'F'):
            self.reset_view()
        elif e.key in ('backspace', 'u'):
            self.zoom_back()
        elif self.on_key and e.key:
            self.on_key(e.key)
