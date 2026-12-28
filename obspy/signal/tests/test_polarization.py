#!/usr/bin/python
# -*- coding: utf-8 -*-
"""
The polarization.core test suite.
"""
import warnings

import numpy as np
import pytest
from scipy import signal

import obspy
from obspy.signal import polarization, util
from obspy.signal.array_analysis import get_spoint


def _create_test_data():
    """
    Test data used for some polarization tests.
    :return:
    """
    x = np.arange(0, 2048 / 20.0, 1.0 / 20.0)
    x *= 2. * np.pi
    y = np.cos(x)
    tr_z = obspy.Trace(data=y)
    tr_z.stats.sampling_rate = 20.
    tr_z.stats.starttime = obspy.UTCDateTime('2014-03-01T00:00')
    tr_z.stats.station = 'POLT'
    tr_z.stats.channel = 'HHZ'
    tr_z.stats.network = 'XX'

    tr_n = tr_z.copy()
    tr_n.data *= 2.
    tr_n.stats.channel = 'HHN'
    tr_e = tr_z.copy()
    tr_e.stats.channel = 'HHE'

    sz = obspy.Stream()
    sz.append(tr_z)
    sz.append(tr_n)
    sz.append(tr_e)
    sz.sort(reverse=True)

    return sz


def _create_rotating_test_data(fs=20.0, npts=2048, f0=3.0, az1=20.0, az2=70.0,
                               inc1=30.0, inc2=75.0):
    """
    Synthetic, rectilinearly polarized 3C signal whose polarization *axis*
    rotates along the trace: the horizontal azimuth ramps linearly from
    ``az1`` to ``az2`` while the incidence angle (measured from the vertical)
    ramps from ``inc1`` to ``inc2`` (the vertical amplitude ``cos(inc)`` thus
    varies too). All three components stay non-zero.

    A correct adaptive-window Vidale analysis must recover both the *time
    varying* azimuth and incidence. Used by the regression test for
    :issue:`3725`, where the covariance was computed from the whole trace
    (collapsing every window onto the trace-averaged direction) instead of
    from the current analysis window.
    """
    t = np.arange(npts) / fs
    carrier = np.cos(2.0 * np.pi * f0 * t)
    theta = np.deg2rad(np.linspace(az1, az2, npts))    # rotating azimuth
    phi = np.deg2rad(np.linspace(inc1, inc2, npts))    # rotating incidence
    data_e = carrier * np.sin(theta) * np.sin(phi)
    data_n = carrier * np.cos(theta) * np.sin(phi)
    data_z = carrier * np.cos(phi)

    st = obspy.Stream()
    for data, chan in [(data_z, 'HHZ'), (data_n, 'HHN'), (data_e, 'HHE')]:
        tr = obspy.Trace(data=np.ascontiguousarray(data, dtype=np.float64))
        tr.stats.sampling_rate = fs
        tr.stats.starttime = obspy.UTCDateTime('2014-03-01T00:00')
        tr.stats.network = 'XX'
        tr.stats.station = 'POLR'
        tr.stats.channel = chan
        st.append(tr)
    st.sort(reverse=True)
    return st


class TestPolarization():
    """
    Test cases for polarization analysis
    """
    @pytest.fixture(autouse=True, scope="function")
    def setup_data(self, testdata):
        # setting up sliding window data
        data_z = np.loadtxt(testdata['MBGA_Z.ASC'])
        data_e = np.loadtxt(testdata['MBGA_E.ASC'])
        data_n = np.loadtxt(testdata['MBGA_N.ASC'])
        n = 256
        fs = 75
        inc = int(0.05 * fs)
        self.data_win_z, self.nwin, self.no_win = \
            util.enframe(data_z, signal.windows.hamming(n), inc)
        self.data_win_e, self.nwin, self.no_win = \
            util.enframe(data_e, signal.windows.hamming(n), inc)
        self.data_win_n, self.nwin, self.no_win = \
            util.enframe(data_n, signal.windows.hamming(n), inc)
        # global test input
        self.fk = [2, 1, 0, -1, -2]
        self.norm = pow(np.max(data_z), 2)
        self.res = np.loadtxt(testdata['3cssan.hy.1.MBGA_Z'])

    def test_polarization(self):
        """
        windowed data
        """
        pol = polarization.eigval(self.data_win_e, self.data_win_n,
                                  self.data_win_z, self.fk, self.norm)
        rms = np.sqrt(np.sum((pol[0] - self.res[:, 34]) ** 2) /
                      np.sum(self.res[:, 34] ** 2))
        assert rms < 1.0e-5
        rms = np.sqrt(np.sum((pol[1] - self.res[:, 35]) ** 2) /
                      np.sum(self.res[:, 35] ** 2))
        assert rms < 1.0e-5
        rms = np.sqrt(np.sum((pol[2] - self.res[:, 36]) ** 2) /
                      np.sum(self.res[:, 36] ** 2))
        assert rms < 1.0e-5
        rms = np.sqrt(np.sum((pol[3] - self.res[:, 40]) ** 2) /
                      np.sum(self.res[:, 40] ** 2))
        assert rms < 1.0e-5
        rms = np.sqrt(np.sum((pol[4] - self.res[:, 42]) ** 2) /
                      np.sum(self.res[:, 42] ** 2))
        assert rms < 1.0e-5
        rms = np.sqrt(np.sum((pol[5][:, 0] - self.res[:, 37]) ** 2) /
                      np.sum(self.res[:, 37] ** 2))
        assert rms < 1.0e-5
        rms = np.sqrt(np.sum((pol[5][:, 1] - self.res[:, 38]) ** 2) /
                      np.sum(self.res[:, 38] ** 2))
        assert rms < 1.0e-5
        rms = np.sqrt(np.sum((pol[5][:, 2] - self.res[:, 39]) ** 2) /
                      np.sum(self.res[:, 39] ** 2))
        assert rms < 1.0e-5
        rms = np.sqrt(np.sum((pol[6] - self.res[:, 41]) ** 2) /
                      np.sum(self.res[:, 41] ** 2))
        assert rms < 1.0e-5
        rms = np.sqrt(np.sum((pol[7] - self.res[:, 43]) ** 2) /
                      np.sum(self.res[:, 43] ** 2))
        assert rms < 1.0e-5

    def test_polarization_1d(self):
        """
        1 dimenstional input --- regression test case for bug #919
        """
        pol = polarization.eigval(self.data_win_e[100, :],
                                  self.data_win_n[100, :],
                                  self.data_win_z[100, :],
                                  self.fk, self.norm)
        pol_5_ref = [2.81387533e-04, 3.18409580e-04, 6.74030846e-04,
                     5.55067015e-01, 4.32938188e-01]
        assert np.allclose(np.concatenate(pol[:5]), pol_5_ref)

    def test_polarization_pm(self):
        st = _create_test_data()
        t = st[0].stats.starttime
        e = st[0].stats.endtime
        wlen = 10.0
        wfrac = 0.1

        out = polarization.polarization_analysis(
            st, win_len=wlen, win_frac=wfrac, frqlow=1.0, frqhigh=5.0,
            verbose=False, stime=t, etime=e, method="pm",
            var_noise=0.0)

        # all values should be equal for the test data, so check first value
        # and make sure all values are almost equal
        assert out["timestamp"][0] == 1393632005.0
        assert out["timestamp"][0] == t + wlen / 2.0
        assert round(abs(out["azimuth"][0]-26.56505117707799), 7) == 0
        assert round(abs(out["incidence"][0]-65.905157447889309), 7) == 0
        assert round(abs(out["azimuth_error"][0]-0.000000), 7) == 0
        assert round(abs(out["incidence_error"][0]-0.000000), 7) == 0
        for key in ["azimuth", "incidence"]:
            got = out[key]
            assert np.allclose(got / got[0], np.ones_like(got), rtol=1e-4)
        for key in ["azimuth_error", "incidence_error"]:
            got = out[key]
            expected = np.empty_like(got)
            expected.fill(got[0])
            assert np.allclose(got, expected, rtol=1e-4, atol=1e-16)
        assert np.allclose(out["timestamp"] - out["timestamp"][0],
                           np.arange(0, 92, 1))

    def test_polarization_flinn(self):
        st = _create_test_data()
        t = st[0].stats.starttime
        e = st[0].stats.endtime
        wlen = 10.0
        wfrac = 0.1

        out = polarization.polarization_analysis(
            st, win_len=wlen, win_frac=wfrac, frqlow=1.0, frqhigh=5.0,
            verbose=False, stime=t, etime=e,
            method="flinn", var_noise=0.0)

        # all values should be equal for the test data, so check first value
        # and make sure all values are almost equal
        assert out["timestamp"][0] == 1393632005.0
        assert out["timestamp"][0] == t + wlen / 2.0
        assert round(abs(out["azimuth"][0]-26.56505117707799), 7) == 0
        assert round(abs(out["incidence"][0]-65.905157447889309), 7) == 0
        assert round(abs(out["rectilinearity"][0]-1.000000), 7) == 0
        assert round(abs(out["planarity"][0]-1.000000), 7) == 0
        for key in ["azimuth", "incidence", "rectilinearity", "planarity"]:
            got = out[key]
            assert np.allclose(got / got[0], np.ones_like(got), rtol=1e-4)
        assert np.allclose(out["timestamp"] - out["timestamp"][0],
                           np.arange(0, 92, 1))

    def test_polarization_vidale(self):
        st = _create_test_data()
        t = st[0].stats.starttime
        e = st[0].stats.endtime

        out = polarization.polarization_analysis(
            st, win_len=10.0, win_frac=0.1, frqlow=1.0, frqhigh=5.0,
            verbose=False, stime=t, etime=e,
            method="vidale", var_noise=0.0)

        # all values should be equal for the test data, so check first value
        # and make sure all values are almost equal
        assert out["timestamp"][0] == 1393632003.0
        assert round(abs(out["azimuth"][0]-26.56505117707799), 7) == 0
        assert round(abs(out["incidence"][0]-65.905157447889309), 7) == 0
        assert round(abs(out["rectilinearity"][0]-1.000000), 7) == 0
        assert round(abs(out["planarity"][0]-1.000000), 7) == 0
        assert round(abs(out["ellipticity"][0]-3.8195545129768958e-06), 7) == 0
        for key in ["azimuth", "incidence", "rectilinearity", "planarity",
                    "ellipticity"]:
            got = out[key]
            assert np.allclose(got / got[0], np.ones_like(got), rtol=1e-4)
        assert np.allclose(out["timestamp"] - out["timestamp"][0],
                           np.arange(0, 97.85, 0.05), rtol=1e-5)

    def test_polarization_vidale_windowed_covariance(self):
        """
        Regression test for :issue:`3725`.

        The adaptive-window Vidale analysis must build the covariance matrix
        from the current analysis window, not from the full trace. For a
        source whose azimuth rotates 20 -> 70 degrees and incidence rotates
        30 -> 75 degrees, the recovered azimuth and incidence must follow
        those rotations; using the full trace instead collapses every window
        onto the trace-averaged direction (azimuth ~45 degrees, incidence
        ~52 degrees, each with a peak-to-peak spread of about 1 degree) and
        smears the rectilinearity down to ~0.7.
        """
        st = _create_rotating_test_data(az1=20.0, az2=70.0, inc1=30.0,
                                        inc2=75.0)
        t = st[0].stats.starttime
        e = st[0].stats.endtime

        out = polarization.polarization_analysis(
            st, win_len=10.0, win_frac=0.1, frqlow=1.0, frqhigh=5.0,
            verbose=False, stime=t, etime=e, method="vidale", var_noise=0.0)

        azimuth = out["azimuth"]
        # azimuth must vary across the trace (the full-trace covariance bug
        # yields a near-constant azimuth) and track the imposed rotation
        assert np.ptp(azimuth) > 30.0
        assert abs(azimuth[:20].mean() - 20.0) < 5.0
        assert abs(azimuth[-20:].mean() - 70.0) < 5.0
        # incidence must likewise track its rotation, not collapse to the
        # trace-averaged value (~52 degrees)
        incidence = out["incidence"]
        assert np.ptp(incidence) > 30.0
        assert abs(incidence[:20].mean() - 30.0) < 6.0
        assert abs(incidence[-20:].mean() - 75.0) < 6.0
        # the per-window motion stays rectilinear; the full-trace covariance
        # bug smears energy over the rotating directions and drops this to ~0.7
        assert np.all(out["rectilinearity"] > 0.95)

    def test_polarization_vidale_noise_threshold(self):
        """
        Regression test for :issue:`3725`.

        With a non-zero noise threshold (``var_noise > 0``) the Vidale
        covariance estimation must exclude low-energy samples inside the
        window instead of attempting to broadcast the full-length signal into
        a shortened array, which previously raised a ``ValueError``.
        """
        st = _create_test_data()
        t = st[0].stats.starttime
        e = st[0].stats.endtime

        out = polarization.polarization_analysis(
            st, win_len=10.0, win_frac=0.1, frqlow=1.0, frqhigh=5.0,
            verbose=False, stime=t, etime=e, method="vidale", var_noise=0.5)

        # must run to completion and return finite results ...
        for key in ["azimuth", "incidence", "rectilinearity", "planarity",
                    "ellipticity"]:
            assert np.all(np.isfinite(out[key]))
        # ... the perfectly rectilinear input must stay rectilinear ...
        assert np.allclose(out["rectilinearity"], 1.0, atol=1e-4)
        assert np.allclose(out["planarity"], 1.0, atol=1e-4)
        # ... and excluding low-energy samples must not shift the recovered
        # orientation away from the known (noise-free) reference values
        assert np.allclose(out["azimuth"], 26.56505117707799, atol=1e-4)
        assert np.allclose(out["incidence"], 65.905157447889309, atol=1e-4)

    @pytest.mark.parametrize("method", ["pm", "flinn", "vidale"])
    @pytest.mark.parametrize("order", ["ZNE", "ENZ"])
    def test_polarization_different_start_times(self, method, order):
        """
        Traces that start at different times must not be shifted against each
        other. The difference in start times was used in seconds instead of
        samples.
        """
        st = _create_rotating_test_data(npts=600)
        start = st[0].stats.starttime
        kwargs = dict(win_len=2.0, win_frac=0.5, frqlow=1.0, frqhigh=5.0,
                      stime=start + 5, etime=start + 25, method=method)
        expected = polarization.polarization_analysis(
            st.copy().trim(start + 2), **kwargs)

        st = obspy.Stream([st.select(component=c)[0] for c in order])
        st.select(component="N")[0].trim(start + 0.5)
        st.select(component="E")[0].trim(start + 2)
        out = polarization.polarization_analysis(st, **kwargs)

        # Vidale's adaptive window depends slightly on the trace length
        n = min(len(out["azimuth"]), len(expected["azimuth"]))
        assert n > 15
        for key in ["azimuth", "incidence"]:
            np.testing.assert_allclose(out[key][:n], expected[key][:n],
                                       atol=1.0)

    def test_polarization_vidale_window_length_uses_offsets(self):
        """
        The adaptive window length must come from the instantaneous frequency
        at the same time as the data. It was taken from the wrong time if the
        traces start before ``stime``.
        """
        # the frequency changes from 2 Hz to 8 Hz and the azimuth oscillates
        fs = 100.0
        t = np.arange(4000) / fs
        sig = np.sin(2 * np.pi * np.where(t < 20, 2, 8) * t)
        azimuth = np.deg2rad(45 + 30 * np.sin(2 * np.pi * t / 3))
        incidence = np.deg2rad(40)
        st = obspy.Stream()
        for comp, data in (("Z", sig * np.cos(incidence)),
                           ("N", -sig * np.sin(incidence) * np.cos(azimuth)),
                           ("E", -sig * np.sin(incidence) * np.sin(azimuth))):
            st += obspy.Trace(data, {"sampling_rate": fs,
                                     "channel": "BH" + comp})
        start = st[0].stats.starttime
        kwargs = dict(win_len=2.0, win_frac=0.1, frqlow=1.0, frqhigh=10.0,
                      stime=start + 4, etime=start + 36, method="vidale")
        expected = polarization.polarization_analysis(
            st.copy().trim(start + 4), **kwargs)

        for starts in [(0, 0, 0), (0, 2, 0.5)]:
            st2 = st.copy()
            for tr, shift in zip(st2, starts):
                tr.trim(start + shift)
            out = polarization.polarization_analysis(st2, **kwargs)
            assert len(out["azimuth"]) == len(expected["azimuth"])
            np.testing.assert_allclose(out["azimuth"], expected["azimuth"],
                                       atol=0.5)

    def test_get_s_point(self):
        """
        Offsets are in samples, like in array_analysis.get_spoint().
        """
        st = _create_test_data()
        start, end = st[0].stats.starttime, st[0].stats.endtime
        st[1].trim(start + 0.5, end - 1.5)
        st[2].trim(start + 3, end - 2)
        spoint, epoint = polarization._get_s_point(st, start + 4, end - 5)
        np.testing.assert_array_equal(spoint, [80, 70, 20])
        np.testing.assert_array_equal(epoint, [100, 70, 60])
        expected = get_spoint(st, start + 4, end - 5)
        np.testing.assert_array_equal([spoint, epoint], expected)

    def test_get_s_point_rounds_once(self):
        """
        Traces that start less than half a sample apart must stay aligned.
        """
        st = _create_test_data()
        start, end = st[0].stats.starttime, st[0].stats.endtime
        st[1].stats.starttime += 0.002
        st[2].stats.starttime += 0.005
        # rounding per trace would give [81, 80, 80] and [98, 99, 99]
        spoint, epoint = polarization._get_s_point(
            st, start + 4.026, end - 4.9245)
        np.testing.assert_array_equal(spoint, [80, 80, 80])
        np.testing.assert_array_equal(epoint, [98, 98, 98])

    def test_get_s_point_warns_about_subsample_shift(self):
        """
        Warn only if the samples of the traces are not aligned.
        """
        st = _create_test_data()
        start, end = st[0].stats.starttime, st[0].stats.endtime
        st[1].trim(start + 0.5)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            polarization._get_s_point(st, start + 1, end)
        st[1].stats.starttime -= 0.02
        with pytest.warns(UserWarning, match="Difference in start times"):
            polarization._get_s_point(st, start + 1, end - 1)
