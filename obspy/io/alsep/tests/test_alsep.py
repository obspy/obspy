# -*- coding: utf-8 -*-
from io import BytesIO

import pytest

from obspy import UTCDateTime
from obspy.io.alsep.core import (_is_pse, _is_wtn, _is_wth,
                                 _read_pse, _read_wtn, _read_wth)


class TestAlsep():
    def test_is_pse(self, testdata):
        """
        Testing ALSEP PSE file format.
        """
        testfile = testdata['pse.a15.1.2.mini']
        assert _is_pse(testfile)
        testfile = testdata['wtn.1.2.mini']
        assert not _is_pse(testfile)
        testfile = testdata['wth.1.5.mini']
        assert not _is_pse(testfile)

    def test_is_wtn(self, testdata):
        """
        Testing ALSEP WTN file format.
        """
        testfile = testdata['pse.a15.1.2.mini']
        assert not _is_wtn(testfile)
        testfile = testdata['wtn.1.2.mini']
        assert _is_wtn(testfile)
        testfile = testdata['wth.1.5.mini']
        assert not _is_wtn(testfile)

    def test_is_wth(self, testdata):
        """
        Testing ALSEP WTH file format.
        """
        testfile = testdata['pse.a15.1.2.mini']
        assert not _is_wth(testfile)
        testfile = testdata['wtn.1.2.mini']
        assert not _is_wth(testfile)
        testfile = testdata['wth.1.5.mini']
        assert _is_wth(testfile)

    def test_read_alsep_pse_file(self, testdata):
        """
        Read ALSEP PSE file test via obspy.core.alsep._read.
        """
        testfile = testdata['pse.a15.1.2.mini']
        stream = _read_pse(testfile)
        assert 10 == len(stream.traces)
        with open(testfile, 'rb') as _:
            stream = _read_pse(_)
            assert 10 == len(stream.traces)
        with open(testfile, 'rb') as _:
            b = BytesIO(_.read())
            b.seek(0)
            stream = _read_pse(b)
            assert 10 == len(stream.traces)

    def test_read_alsep_pse_file_with_ignore_error(self, testdata):
        """
        Read ALSEP PSE file test via obspy.core.alsep._read.
        """
        testfile = testdata['pse.a15.1.2.mini']
        stream = _read_pse(testfile, ignore_error=True)
        assert 4654 == len(stream.traces)

    def test_read_alsep_wtn_file(self, testdata):
        """
        Read ALSEP WTN file test via obspy.core.alsep._read.
        """
        testfile = testdata['wtn.1.2.mini']
        stream = _read_wtn(testfile)
        assert 27 == len(stream.traces)
        with open(testfile) as _:
            stream = _read_wtn(_)
        assert 27 == len(stream.traces)
        with open(testfile, 'rb') as _:
            content = BytesIO(_.read())
        stream = _read_wtn(content)
        assert 27 == len(stream.traces)

    def test_read_alsep_wth_file(self, testdata):
        """
        Read ALSEP WTH file test via obspy.core.alsep._read.
        """
        testfile = testdata['wth.1.5.mini']
        stream = _read_wth(testfile)
        assert 12 == len(stream.traces)
        assert stream[0].stats.starttime == UTCDateTime(
            1976, 8, 19, 6, 21, 30, 60000)
        with open(testfile) as _:
            stream = _read_wth(_)
        assert 12 == len(stream.traces)
        with open(testfile, 'rb') as _:
            content = BytesIO(_.read())
        stream = _read_wth(content)
        assert 12 == len(stream.traces)

    def test_single_header_wtn(self, testdata):
        """
        Read single header WTN file test
        """
        testfile = testdata['wtn.6.30.mini']
        stream = _read_wtn(testfile)
        assert 18 == len(stream.traces)
        with open(testfile) as _:
            stream = _read_wtn(_)
        assert 18 == len(stream.traces)
        with open(testfile, 'rb') as _:
            content = BytesIO(_.read())
        stream = _read_wtn(content)
        assert 18 == len(stream.traces)

    def test_single_header_wth(self, testdata):
        """
        Read single header WTH file test
        """
        testfile = testdata['wth.5.6.mini']
        stream = _read_wth(testfile)
        st_geophone1 = stream.select(id='XA.S17..GP1')
        assert 3 == len(st_geophone1)

    def test_pse_new_format(self, testdata):
        """
        Read PSE new format which does not have Apollo 12 SPZ
        """
        testfile = testdata['pse.a12.6.117.mini']
        stream = _read_pse(testfile)
        st_spz = stream.select(id='XA.S12..SPZ')
        assert 0 == len(st_spz)

    def test_frame_loss(self, testdata):
        """
        Check frame with many time skipping
        """
        testfile = testdata['pse.a14.4.171.mini']
        stream = _read_pse(testfile)
        st_lpx = stream.select(id='XA.S14..LPX')
        assert 1 == len(st_lpx)

    def test_pse_read_year_option(self, testdata):
        """
        Read pse data with year option to overwrite year
        """
        testfile = testdata['pse.a12.10.91.mini']
        stream = _read_pse(testfile)
        st_lpx = stream.select(id='XA.S12..LPX')
        assert 1976 == st_lpx[0].times("utcdatetime")[0].year

        stream = _read_pse(testfile, year=1975)
        st_lpx = stream.select(id='XA.S12..LPX')
        assert 1975 == st_lpx[0].times("utcdatetime")[0].year

    @pytest.mark.parametrize("year, counter, expected", [
        (1971, 18_219_235_580, "1971-07-29T20:53:55.580"),
        (1972, 86_400_000, "1972-01-01"),
        (1972, 60 * 86_400_000, "1972-02-29"),
        (1972, 367 * 86_400_000 - 1, "1972-12-31T23:59:59.999"),
        (1973, 86_400_000, "1973-01-01"),
        (1973, 366 * 86_400_000 - 1, "1973-12-31T23:59:59.999"),
    ])
    def test_pse_frame_date(self, testdata, year, counter, expected):
        # Replace the timestamp of the first frame in a valid S14 record.
        with open(testdata['pse.a14.4.171.mini'], 'rb') as fh:
            record = bytearray(fh.read(19456))
        record[8:10] = year.to_bytes(2, 'big')
        word = (counter << 4) | (record[20] & 15)
        record[16:21] = word.to_bytes(5, 'big')
        stream = _read_pse(BytesIO(record), ignore_error=True)
        assert stream[0].stats.starttime == UTCDateTime(expected)

    def test_wtn_last_observation_day(self):
        # A single S12 frame with valid sync at the last millisecond of day 273.
        header = bytearray(16)
        header[:2] = (3).to_bytes(2, 'big')
        header[8:10] = (1977).to_bytes(2, 'big')
        frame = bytearray(96)
        frame[5] = 1 << 5
        frame[8:10] = (0b11100010010 << 5).to_bytes(2, 'big')
        midnight = 274 * 86_400_000
        frame[:5] = ((midnight - 1) << 4).to_bytes(5, 'big')
        stream = _read_wtn(BytesIO(header + frame))
        assert stream
        assert stream[0].stats.starttime == UTCDateTime(
            1977, 9, 30, 23, 59, 59, 999000)
        frame[:5] = (midnight << 4).to_bytes(5, 'big')
        assert not _read_wtn(BytesIO(header + frame))
