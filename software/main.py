# pylint: skip-file
# flake8: noqa
# type: ignore
# ZT - 2026
import numpy as np
from numpy.typing import NDArray
from typing import Literal
import copy
import matplotlib.pyplot as plt
import src.tetraphymac.logical_channels as tetraLch
import src.tetraphymac.physical_channels as tetraPhy
import src.tetraphymac.transmitter as tetraTx
import src.tetraphymac.tx_rx_utilities as tetraUtil
import src.tetraphymac.constants as tetraConstants
import src.tetraphymac.measurements as tetraMeas
import src.tetraphymac.simulation_streaming as tetraStream

from src.tetraphymac.simulation_streaming import BurstBlock
from src.tetraphymac.tx_rx_utilities import NUMBER_OF_FRACTIONAL_BITS

def spectrum_db(x, Fs, n=131072):
    x = np.asarray(x)
    X = np.fft.fftshift(np.fft.fft(x, n=n))
    f = np.fft.fftshift(np.fft.fftfreq(n, d=1/Fs))
    P = (np.abs(X)**2) / (len(x)**2 * 50)
    return f, P

def bandpower(f, P, flo, fhi):
    idx = (f >= flo) & (f <= fhi)
    return P[idx].sum()

def channel_power(f, P, fc, B, window, N):
    half = B/2
    bp = bandpower(f, P, fc-half, fc+half)
    if window == "hann":
        bp /= np.mean(np.hanning(N))
    return bp

def spectrum_and_acpr(yreal, yideal, Fs, window: Literal['ones'] | Literal['hann'] = 'hann'):
    if yideal is not None:
        if window == "ones":
            windowIdeal = np.ones(len(yideal), dtype=np.float64)
        elif window == "hann":
            windowIdeal = np.hanning(len(yideal))

    if window == "ones":
        windowReal = np.ones(len(yreal), dtype=np.float64)
    elif window == "hann":
        windowReal = np.hanning(len(yreal))

    f, Pyreal = spectrum_db(yreal*windowReal, Fs)
    if yideal is not None:
        f2, Pyideal = spectrum_db(yideal*windowIdeal, Fs)

    B = ((1.35)*tetraTx.TETRA_SYMBOL_RATE)/2

    Pch0_r  =  channel_power(f, Pyreal, 0.0,  B, window, len(yreal))
    Pch25_r = 10*np.log10((channel_power(f, Pyreal, 25e3, B/2, window, len(yreal)) + 1e-32) / (Pch0_r + 1e-32))
    Pch50_r = 10*np.log10((channel_power(f, Pyreal, 50e3, B/2, window, len(yreal)) + 1e-32) / (Pch0_r + 1e-32))
    Pch75_r = 10*np.log10((channel_power(f, Pyreal, 75e3, B/2, window, len(yreal)) + 1e-32) / (Pch0_r + 1e-32))
    Pch100_250_r = 10*np.log10((channel_power(f, Pyreal, 175e3, 150E3, window, len(yreal)) + 1e-32) / (Pch0_r + 1e-32))
    Pch250_500_r = 10*np.log10((channel_power(f, Pyreal, 375e3, 250E3, window, len(yreal)) + 1e-32) / (Pch0_r + 1e-32))
    print("\nStatistics for Real Quantized Specturm")
    print(f"Signal Power (dBm): {10*np.log10(Pch0_r) +33}")
    print(f"25khz (dBc): {Pch25_r}")
    print(f"50khz (dBc): {Pch50_r}")
    print(f"75khz (dBc): {Pch75_r}")
    print(f"100-250khz (dBc): {Pch100_250_r}")
    print(f"250-500khz (dBc): {Pch250_500_r}")

    if yideal is not None:
        print("\nStatistics for Ideal Specturm")
        Pch0_i  =  channel_power(f, Pyideal, 0.0,  B, window, len(yreal))
        Pch25_i = 10*np.log10((channel_power(f2, Pyideal, 25e3, B, window, len(yreal)) + 1e-32) / (Pch0_i + 1e-32))
        Pch50_i = 10*np.log10((channel_power(f2, Pyideal, 50e3, B, window, len(yreal)) + 1e-32) / (Pch0_i + 1e-32))
        Pch75_i = 10*np.log10((channel_power(f2, Pyideal, 75e3, B, window, len(yreal)) + 1e-32) / (Pch0_i + 1e-32))
        Pch100_250_i = 10*np.log10((channel_power(f2, Pyideal, 175e3, 150E3, window, len(yreal)) + 1e-32) / (Pch0_i + 1e-32))
        Pch250_500_i = 10*np.log10((channel_power(f2, Pyideal, 375e3, 250E3, window, len(yreal)) + 1e-32) / (Pch0_i + 1e-32))

        print(f"Signal Power (dBm): {10*np.log10(Pch0_i)+33}")
        print(f"25khz (dBc): {Pch25_i}")
        print(f"50khz (dBc): {Pch50_i}")
        print(f"75khz (dBc): {Pch75_i}")
        print(f"100-250khz (dBc): {Pch100_250_i}")
        print(f"250-500khz (dBc): {Pch250_500_i}")

    plt.figure()
    plt.plot(f, (10*np.log10(Pyreal + 1e-32)+30), label="Quantized")
    if yideal is not None:
        plt.plot(f, (10*np.log10(Pyideal + 1e-32)+30), label="Float")
    plt.grid(True)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dBm)")
    plt.xlim(-1.0E6, 1.0E6)
    plt.title("FFT of Signal(s)")
    plt.legend()
    plt.show()

def power_envelope(yreal, yideal, Fs, overlay:bool = False):

    n = len(yreal)
    t = np.arange(n) / Fs

    env_real = 10*np.log10(((np.abs(yreal[:n])**2) / 50) + 1e-25) + 30
    if yideal is not None:
        assert len(yreal) == len(yideal)
        env_ideal = 10*np.log10(((np.abs(yideal[:n])**2) / 50) + 1e-25) + 30


    if yideal is not None:
        if not overlay:
            _, ax = plt.subplots(2,1,sharex=True)
            ax[0].plot(t, env_ideal,     label="float with ramp")
            ax[0].grid(True)
            ax[0].legend()
            ax[0].set_ylabel("|y| (dBm) ideal")

            ax[1].plot(t, env_real,     label="quantized with ramp")
            ax[1].grid(True)
            ax[1].legend()
            ax[1].set_ylabel("|y| (dBm) quant")
            ax[1].set_xlabel("Time (s)")
            plt.tight_layout()
            plt.show()
        else:
            plt.figure()
            plt.plot(t, env_real, label="quantized with ramp")
            plt.plot(t, env_ideal, label="float with ramp")
            plt.grid(True)
            plt.legend()
            plt.ylabel("|y| (dBm)")
            plt.xlabel("Time (s)")
            plt.show()
    else:
        plt.figure()
        plt.plot(t, env_real, label="quantized with ramp")
        plt.grid(True)
        plt.legend()
        plt.ylabel("|y| (dBm) quant")
        plt.xlabel("Time (s)")
        plt.show()


def plot_burst_blocks(burst_blocks_1: list[BurstBlock], burst_blocks_2: list[BurstBlock] | None = None,
                      envelope_scale: Literal['db', 'linear'] = 'db',
                      sample_rate_division: int = 1,
                      include_lookahead: bool = False,
                      include_digital: bool = False) -> None:
    digital_rate = tetraConstants.TETRA_SYMBOL_RATE
    sample_rate = tetraConstants.TETRA_TX_SIMULATION_SAMPLE_RATE / sample_rate_division

    sample_scale_factor_1 = 1
    sample_scale_factor_2 = 1
    last_tx_index_1 = -1
    last_tx_index_2 = -1

    time_1 = 0.0
    time_2 = 0.0

    burst_1_x_list: list[NDArray[np.float64]] = []
    burst_1_y_list: list[NDArray[np.complex128]] = []
    burst_2_x_list: list[NDArray[np.float64]] = []
    burst_2_y_list: list[NDArray[np.complex128]] = []

    for index, burst in enumerate(burst_blocks_1):
        burst_duration = burst.duration * tetraConstants.TIMESLOT_SYMBOL_LENGTH / (2 * tetraConstants.TETRA_SYMBOL_RATE)

        if burst.null_burst:
            # append null to stop lines connected null padded bursts from each other
            burst_1_x_list.append(np.array([time_1]))
            burst_1_y_list.append(np.array([np.nan + 1j*np.nan]))
            time_1 += burst_duration
        else:
            # Make sure the number of samples lines up with expectations
            if burst.has_samples:
                if isinstance(burst.samples, tuple):
                    i_1, q_1 = burst.samples
                    expected_samples = round(burst_duration * sample_rate)
                    assert i_1.size == q_1.size == expected_samples

                    if burst.samples[0].dtype == np.int64:
                        sample_scale_factor_1 = float((1 << NUMBER_OF_FRACTIONAL_BITS))
                    else:
                        sample_scale_factor_1 = 1.0

                    i_1 = i_1.astype(np.float64) / sample_scale_factor_1
                    q_1 = q_1.astype(np.float64) / sample_scale_factor_1
                    y_1 = i_1 + 1j*q_1
                else:
                    y_1 = burst.samples

                # generate sample timestamps relative to the burst start, and adjust for time offset
                t_1 = time_1 + np.arange(y_1.size) / sample_rate

                burst_1_x_list.append(t_1)
                burst_1_y_list.append(y_1)
                last_tx_index_1 = index
                time_1 += burst_duration
            

    if include_lookahead:
        if burst_blocks_1[last_tx_index_1].has_lookahead:
            burst = burst_blocks_1[last_tx_index_1]
            if burst.has_lookahead:
                if isinstance(burst.lookahead_samples, tuple):
                    i_1, q_1 = burst.lookahead_samples

                    if burst.lookahead_samples[0].dtype == np.int64:
                        sample_scale_factor_1 = float((1 << NUMBER_OF_FRACTIONAL_BITS))
                    else:
                        sample_scale_factor_1 = 1.0

                    i_1 = i_1.astype(np.float64) / sample_scale_factor_1
                    q_1 = q_1.astype(np.float64) / sample_scale_factor_1
                    y_1 = i_1 + 1j*q_1
                else:
                    y_1 = burst.lookahead_samples

                # generate sample timestamps relative to the burst start, and adjust for time offset
                t_1 = time_1 + np.arange(y_1.size) / sample_rate

                burst_1_x_list.append(t_1)
                burst_1_y_list.append(y_1)

    if burst_blocks_2 is not None:
        for index, burst in enumerate(burst_blocks_2):
            burst_duration = (burst.duration * tetraConstants.TIMESLOT_SYMBOL_LENGTH /
                              (2 * tetraConstants.TETRA_SYMBOL_RATE))

            if burst.null_burst:
                # append null to stop lines connected null padded bursts from each other
                burst_2_x_list.append(np.array([time_2]))
                burst_2_y_list.append(np.array([np.nan + 1j*np.nan]))
                time_2 += burst_duration
            else:
                if burst.has_samples:
                    if isinstance(burst.samples, tuple):
                        # Make sure the number of samples lines up with expectations
                        i_1, q_1 = burst.samples
                        expected_samples = round(burst_duration * sample_rate)
                        assert i_1.size == q_1.size == expected_samples

                        if burst.samples[0].dtype == np.int64:
                            sample_scale_factor_2 = float((1 << NUMBER_OF_FRACTIONAL_BITS))
                        else:
                            sample_scale_factor_2 = 1.0
                        i_1 = i_1.astype(np.float64) / sample_scale_factor_2
                        q_1 = q_1.astype(np.float64) / sample_scale_factor_2
                        
                        y_1 = i_1 + 1j*q_1
                    else:
                        y_1 = burst.samples

                    # generate sample timestamps relative to the burst start, and adjust for time offset
                    t_1 = time_2 + np.arange(y_1.size) / sample_rate

                    burst_2_x_list.append(t_1)
                    burst_2_y_list.append(y_1)
                    last_tx_index_2 = index
                    time_2 += burst_duration

        if include_lookahead:
            if burst_blocks_2[last_tx_index_2].has_lookahead:
                burst = burst_blocks_2[last_tx_index_2]
                if burst.has_lookahead:
                    if isinstance(burst.lookahead_samples, tuple):
                        i_1, q_1 = burst.lookahead_samples
        
                        if burst.lookahead_samples[0].dtype == np.int64:
                            sample_scale_factor_2 = float((1 << NUMBER_OF_FRACTIONAL_BITS))
                        else:
                            sample_scale_factor_2 = 1.0
        
                        i_1 = i_1.astype(np.float64) / sample_scale_factor_2
                        q_1 = q_1.astype(np.float64) / sample_scale_factor_2
                        y_1 = i_1 + 1j*q_1
                    else:
                        y_1 = burst.lookahead_samples
        
                    # generate sample timestamps relative to the burst start, and adjust for time offset
                    t_1 = time_2 + np.arange(y_1.size) / sample_rate
        
                    burst_2_x_list.append(t_1)
                    burst_2_y_list.append(y_1)
    
    ydata_1 = np.concatenate(burst_1_y_list)
    xdata_1 = np.concatenate(burst_1_x_list)

    if envelope_scale == 'db':
        ydata_1 = 10*np.log10(np.abs(ydata_1)**2 + 1e-25)
    else:
        ydata_1 = np.abs(ydata_1)**2 + 1e-25

    if burst_blocks_2 is not None:
        ydata_2 = np.concatenate(burst_2_y_list)
        xdata_2 = np.concatenate(burst_2_x_list)

        if envelope_scale == 'db':
            ydata_2 = 10*np.log10(np.abs(ydata_2)**2 + 1e-25)
        else:
            ydata_2 = np.abs(ydata_2)**2 + 1e-25
    if include_digital:
        _, ax = plt.subplots(2,1,sharex=True)
        ax[0].plot(xdata_1, ydata_1, label="Real")
        if burst_blocks_2 is not None:
            ax[0].plot(xdata_2, ydata_2, label="Ideal")
        ax[0].grid(True)
        ax[0].legend()
        if envelope_scale == 'db':
            ax[0].set_ylabel("dBpower")
        else:
            ax[0].set_ylabel("Power")
        plt.tight_layout()
        plt.show()
    else:
        _, ax = plt.subplots(1,1,sharex=True)
        ax.plot(xdata_1, ydata_1, label="Real")
        if burst_blocks_2 is not None:
            ax.plot(xdata_2, ydata_2, label="Ideal")
        ax.grid(True)
        ax.legend()
        if envelope_scale == Literal['db']:
            ax.set_ylabel("dBpower")
        else:
            ax.set_ylabel("Power")
        plt.tight_layout()
        plt.show()


def main():
    ss = np.random.SeedSequence(12345)
    Fs2 = tetraConstants.TETRA_TX_SIMULATION_SAMPLE_RATE

    # Create and force calibration for real and ideal transmitter objects
    tx_real = tetraTx.RealTransmitter(ss)
    tx_real.force_calibration()
    tx_ideal = tetraTx.IdealTransmitter(ss)
    tx_ideal.force_calibration()

    # Generate logical channels for traffic and control subslot bursts
    pkt_traffic_ch = tetraLch.TCH_4_8(n=1, seed_seq=ss)
    pkt_control_ch = tetraLch.SCH_HU(seed_seq=ss)

    # Spin up a  burststreambuilder to help with scheduling and generating `BurstBlocks`
    tetra_streamer = tetraStream.BurstStreamBuilder()
    tetra_streamer.schedule_bursts(burst_type=tetraPhy.NormalUplinkBurst,
                                    input_logical_ch=([pkt_traffic_ch],),
                                    start_time=tetraPhy.TDMATime(),
                                    ms_adj_slot_ramp_bypass=True,
                                    continuous_with_prior_blocks=False,
                                    forced_scheduling=True,
                                    fill_empty_channels=True)
    start_time = tetraPhy.TDMATime(absolute_counter=3)
    tetra_streamer.schedule_bursts(burst_type=tetraPhy.ControlUplink,
                                input_logical_ch=([pkt_control_ch],),
                                start_time=start_time,
                                ms_adj_slot_ramp_bypass=True,
                                continuous_with_prior_blocks=False,
                                forced_scheduling=True,
                                fill_empty_channels=True)

    # Get the scheduled burst and print out the metadata
    burst_list = tetra_streamer.get_scheduled_bursts(return_all_future_bursts=True, increment_time_on_call=False)
    for burst in burst_list:
        print(burst.print_short())

    # Copy the burst for use by the ideal transmitter
    burst_list_2 = copy.deepcopy(burst_list)

    # Transmit the real and ideal bursts
    lookahead = 30*640
    burst_test_2 = tx_ideal.transmit_burst(burst_list_2, 'ALL', lookahead, repeatable=False, debug_return_stage='baseband')
    burst_list = tx_real.transmit_burst(burst_list, 'ALL', lookahead, repeatable=False, debug_return_stage='baseband')
    plot_burst_blocks(burst_test_2, burst_list, sample_rate_division=1, include_lookahead=True)

    burst_1 = burst_list[0]
    results_dict = tetraMeas.tx_acpr_measurement(burst_1.samples, burst_1.sn_0_sample_index * 640, burst_1.sn_max_sample_index * 640,
                                                 sample_rate=Fs2)
    print(results_dict)
    results_dict = tetraMeas.tx_wideband_noise_measurement(burst_1.samples, burst_1.sn_0_sample_index * 640, burst_1.sn_max_sample_index * 640,
                                                           sample_rate=Fs2)
    print(results_dict)
    tetraMeas.psd_welch(burst_1.samples, burst_1.sn_0_sample_index * 640, burst_1.sn_max_sample_index * 640,
                        sample_rate=Fs2)


def test_all_continuation_lookahead_reservation():
    ss = np.random.SeedSequence(12345)
    Fs2 = tetraConstants.TETRA_TX_SIMULATION_SAMPLE_RATE

    # Create and force calibration for real and ideal transmitter objects
    tx_real = tetraTx.RealTransmitter(ss)
    tx_real.force_calibration()
    tx_ideal = tetraTx.RealTransmitter(ss)
    tx_ideal.force_calibration()

    # Generate logical channels for traffic and control subslot bursts
    pkt_traffic_ch = tetraLch.TCH_4_8(n=4, seed_seq=ss)
    pkt_control_ch = tetraLch.SCH_HU(seed_seq=ss)

    # Spin up a  burststreambuilder to help with scheduling and generating `BurstBlocks`
    tetra_streamer = tetraStream.BurstStreamBuilder()
    tetra_streamer.schedule_bursts(burst_type=tetraPhy.NormalUplinkBurst,
                                    input_logical_ch=([pkt_traffic_ch],),
                                    start_time=tetraPhy.TDMATime(),
                                    ms_adj_slot_ramp_bypass=True,
                                    continuous_with_prior_blocks=False,
                                    forced_scheduling=True,
                                    fill_empty_channels=True)

    # Get the scheduled burst and print out the metadata
    burst_list = tetra_streamer.get_scheduled_bursts(return_all_future_bursts=True, increment_time_on_call=False)
    for burst in burst_list:
        print(burst.print_short())

    # Copy the burst for use by the ideal transmitter
    burst_list_2 = copy.deepcopy(burst_list)

    # Transmit the real and ideal bursts
    lookahead = 30*640
    burst_test_2 = tx_ideal.transmit_burst(burst_list_2, 'ALL', lookahead, repeatable=False, debug_return_stage='dsp')
    burst_test = tx_real.transmit_burst(burst_list[:3], 'ALL', lookahead, repeatable=False, debug_return_stage='dsp')
    assert burst_list[0].has_samples
    assert burst_list[1].has_samples
    assert burst_list[1].has_lookahead
    assert not burst_list[2].has_samples
    assert not burst_list[3].has_samples
    assert tx_real.previous_tx_burst.end_time == burst_list[1].end_time
    assert tx_real.previous_tx_burst.stream_position == burst_list[1].stream_position

    plot_burst_blocks(burst_test_2, burst_list, sample_rate_division=10, include_lookahead=True)
    burst_test = tx_real.transmit_burst(burst_list, 'ALL', lookahead, repeatable=False, debug_return_stage='dsp')
    assert burst_list[2].has_samples
    assert burst_list[3].has_samples
    assert tx_real.previous_tx_burst.end_time == burst_list[3].end_time
    for index in range(4):
        i_ref, q_ref = burst_list_2[index].samples
        i_test, q_test = burst_list[index].samples

        assert np.array_equal(i_ref, i_test), f"I mismatch at burst {index}"
        assert np.array_equal(q_ref, q_test), f"Q mismatch at burst {index}"
    plot_burst_blocks(burst_test_2, burst_list, sample_rate_division=10, include_lookahead=True)

def test_null_subslot_lookahead_agreeance_one_v_all_mode():
    ss = np.random.SeedSequence(12345)
    Fs2 = tetraConstants.TETRA_TX_SIMULATION_SAMPLE_RATE

    # Create and force calibration for real and ideal transmitter objects
    tx_real = tetraTx.RealTransmitter(ss)
    tx_real.force_calibration()
    tx_ideal = tetraTx.RealTransmitter(ss)
    tx_ideal.force_calibration()

    # Generate logical channels for traffic and control subslot bursts
    pkt_traffic_ch = tetraLch.TCH_4_8(n=4, seed_seq=ss)
    pkt_control_ch = tetraLch.SCH_HU(seed_seq=ss)

    # Spin up a  burststreambuilder to help with scheduling and generating `BurstBlocks`
    tetra_streamer = tetraStream.BurstStreamBuilder()
    tetra_streamer.schedule_bursts(burst_type=tetraPhy.NormalUplinkBurst,
                                    input_logical_ch=([pkt_traffic_ch],),
                                    start_time=tetraPhy.TDMATime(),
                                    ms_adj_slot_ramp_bypass=True,
                                    continuous_with_prior_blocks=False,
                                    forced_scheduling=True,
                                    fill_empty_channels=True)
    ssn2_time = tetraPhy.TDMATime(absolute_counter=9)
    tetra_streamer.schedule_bursts(burst_type=tetraPhy.ControlUplink,
                                input_logical_ch=([pkt_control_ch,],),
                                start_time=ssn2_time,
                                ms_adj_slot_ramp_bypass=True,
                                continuous_with_prior_blocks=True,
                                forced_scheduling=True,
                                fill_empty_channels=True)

    # Get the scheduled burst and print out the metadata
    burst_list = tetra_streamer.get_scheduled_bursts(return_all_future_bursts=True, increment_time_on_call=False)
    for burst in burst_list:
        print(burst.print_short())

    # Copy the burst for use by the ideal transmitter
    burst_list_2 = copy.deepcopy(burst_list)

    # Transmit the real and ideal bursts
    lookahead = 30*640
    burst_returns: list[list[BurstBlock]] = []
    for index, burst in enumerate(burst_list_2):
        burst_t = tx_ideal.transmit_burst(burst_list_2, 'ONE_BURST', tx_lookahead_samples=lookahead, repeatable=False,
                                          debug_return_stage='dsp')
        burst_returns.append(burst_t)
    burst_test = tx_real.transmit_burst(burst_list, 'ALL', None, repeatable=False,
                                        debug_return_stage='dsp')

    # 1st burst
    i_all, q_all = burst_test[0].samples
    i_one, q_one = burst_returns[0][0].samples

    plot_burst_blocks(burst_test, burst_returns[0], sample_rate_division=10, include_lookahead=True)
    assert np.array_equal(i_all, i_one), f"I mismatch at burst {index}"
    assert np.array_equal(q_all, q_one), f"Q mismatch at burst {index}"
    assert burst_returns[0][0].has_lookahead
    lookahead_len = burst_returns[0][0].lookahead_samples[0].size
    i_all, q_all = burst_test[1].samples
    i_la, q_la = burst_returns[0][0].lookahead_samples

    assert np.array_equal(i_all[:lookahead_len], i_la), "I lookahead mismatch"
    assert np.array_equal(q_all[:lookahead_len], q_la), "Q lookahead mismatch"
    # 2nd burst
    i_all, q_all = burst_test[1].samples
    i_one, q_one = burst_returns[1][0].samples

    assert np.array_equal(i_all, i_one), f"I mismatch at burst {index}"
    assert np.array_equal(q_all, q_one), f"Q mismatch at burst {index}"
    assert burst_returns[1][0].has_lookahead
    lookahead_len = burst_returns[1][0].lookahead_samples[0].size
    i_all, q_all = burst_test[2].samples
    i_la, q_la = burst_returns[1][0].lookahead_samples

    assert np.array_equal(i_all[:lookahead_len], i_la), "I lookahead mismatch"
    assert np.array_equal(q_all[:lookahead_len], q_la), "Q lookahead mismatch"

    # 3rd burst
    i_all, q_all = burst_test[2].samples
    i_one, q_one = burst_returns[2][0].samples

    assert np.array_equal(i_all, i_one), f"I mismatch at burst {index}"
    assert np.array_equal(q_all, q_one), f"Q mismatch at burst {index}"
    assert burst_returns[2][0].has_lookahead
    lookahead_len = burst_returns[2][0].lookahead_samples[0].size
    i_all, q_all = burst_test[3].samples
    i_la, q_la = burst_returns[2][0].lookahead_samples

    assert np.array_equal(i_all[:lookahead_len], i_la), "I lookahead mismatch"
    assert np.array_equal(q_all[:lookahead_len], q_la), "Q lookahead mismatch"

    # 4th burst
    i_all, q_all = burst_test[3].samples
    i_one, q_one = burst_returns[3][0].samples

    assert np.array_equal(i_all, i_one), f"I mismatch at burst {index}"
    assert np.array_equal(q_all, q_one), f"Q mismatch at burst {index}"
    assert not burst_returns[3][0].has_lookahead
    # 5th null
    assert burst_test[4].null_burst
    assert burst_returns[4][0].null_burst

    # 6th burst
    i_all, q_all = burst_test[5].samples
    i_one, q_one = burst_returns[4][1].samples

    assert np.array_equal(i_all, i_one), f"I mismatch at burst {index}"
    assert np.array_equal(q_all, q_one), f"Q mismatch at burst {index}"
    assert not burst_returns[4][1].has_lookahead

    plot_burst_blocks(burst_test, None, sample_rate_division=10)

def test_discontinuous_all_v_one_and_lookahead_agreeance():
    ss = np.random.SeedSequence(12345)
    Fs2 = tetraConstants.TETRA_TX_SIMULATION_SAMPLE_RATE

    # Create and force calibration for real and ideal transmitter objects
    tx_real = tetraTx.RealTransmitter(ss)
    tx_real.force_calibration()
    tx_ideal = tetraTx.RealTransmitter(ss)
    tx_ideal.force_calibration()

    # Generate logical channels for traffic and control subslot bursts
    pkt_traffic_ch = tetraLch.TCH_4_8(n=1, seed_seq=ss)
    pkt_control_ch = tetraLch.SCH_HU(seed_seq=ss)

    # Spin up a  burststreambuilder to help with scheduling and generating `BurstBlocks`
    tetra_streamer = tetraStream.BurstStreamBuilder()
    tetra_streamer.schedule_bursts(burst_type=tetraPhy.NormalUplinkBurst,
                                    input_logical_ch=([pkt_traffic_ch, pkt_traffic_ch],),
                                    ms_adj_slot_ramp_bypass=False,
                                    continuous_with_prior_blocks=False,
                                    forced_scheduling=True,
                                    fill_empty_channels=True)
    
    tetra_streamer.schedule_bursts(burst_type=tetraPhy.ControlUplink,
                                input_logical_ch=([pkt_control_ch, pkt_control_ch],),
                                ms_adj_slot_ramp_bypass=True,
                                continuous_with_prior_blocks=True,
                                forced_scheduling=True,
                                fill_empty_channels=True)

    # Get the scheduled burst and print out the metadata
    burst_list = tetra_streamer.get_scheduled_bursts(return_all_future_bursts=True, increment_time_on_call=False)
    for burst in burst_list:
        print(burst.print_short())

    # Copy the burst for use by the ideal transmitter
    burst_list_2 = copy.deepcopy(burst_list)

    # Transmit the real and ideal bursts
    lookahead = 30*640
    for index, burst in enumerate(burst_list_2):
        _ = tx_ideal.transmit_burst(burst_list_2, 'ONE_BURST', tx_lookahead_samples=lookahead, repeatable=False,
                                    debug_return_stage='dsp')

    _ = tx_real.transmit_burst(burst_list, 'ALL', None, repeatable=False, debug_return_stage='dsp')

    assert len(burst_list) == len(burst_list_2) == 4

    for index in range(len(burst_list)):
        # Verify that samples within the same burst block match between modes
        i_all, q_all = burst_list[index].samples
        i_one, q_one = burst_list_2[index].samples
        assert np.array_equal(i_all, i_one), f"I mismatch at burst {index}"
        assert np.array_equal(q_all, q_one), f"Q mismatch at burst {index}"
        if index < len(burst_list)-1:
            # verify that lookahead matches subsequent burstblock
            assert burst_list_2[index].lookahead_samples is not None
            i_la, q_la = burst_list_2[index].lookahead_samples
            i_all, q_all = burst_list[index+1].samples

            lookahead_length = i_la.size
            assert lookahead_length > 0
            assert i_la.size == q_la.size

            # check just the lookahead portion
            assert np.array_equal(i_all[:lookahead_length], i_la), "I lookahead mismatch"
            assert np.array_equal(q_all[:lookahead_length], q_la), "Q lookahead mismatch"



    plot_burst_blocks(burst_list, burst_list_2, sample_rate_division=10)

def test_discontinuous_request_lookahead_agreeance():
    ss = np.random.SeedSequence(12345)
    Fs2 = tetraConstants.TETRA_TX_SIMULATION_SAMPLE_RATE

    # Create and force calibration for real and ideal transmitter objects
    tx_real = tetraTx.RealTransmitter(ss)
    tx_real.force_calibration()
    tx_ideal = tetraTx.RealTransmitter(ss)
    tx_ideal.force_calibration()

    # Generate logical channels for traffic and control subslot bursts
    pkt_traffic_ch = tetraLch.TCH_4_8(n=1, seed_seq=ss)
    pkt_control_ch = tetraLch.SCH_HU(seed_seq=ss)

    # Spin up a  burststreambuilder to help with scheduling and generating `BurstBlocks`
    tetra_streamer = tetraStream.BurstStreamBuilder()
    tetra_streamer.schedule_bursts(burst_type=tetraPhy.NormalUplinkBurst,
                                    input_logical_ch=([pkt_traffic_ch, pkt_traffic_ch],),
                                    ms_adj_slot_ramp_bypass=False,
                                    continuous_with_prior_blocks=False,
                                    forced_scheduling=True,
                                    fill_empty_channels=True)
    
    tetra_streamer.schedule_bursts(burst_type=tetraPhy.ControlUplink,
                                input_logical_ch=([pkt_control_ch, pkt_control_ch],),
                                ms_adj_slot_ramp_bypass=True,
                                continuous_with_prior_blocks=True,
                                forced_scheduling=True,
                                fill_empty_channels=True)

    # Get the scheduled burst and print out the metadata
    burst_list = tetra_streamer.get_scheduled_bursts(return_all_future_bursts=True, increment_time_on_call=False)
    for burst in burst_list:
        print(burst.print_short())

    # Copy the burst for use by the ideal transmitter
    burst_list_2 = copy.deepcopy(burst_list)

    # Transmit the real and ideal bursts:
    lookahead = 30*64*10  # Recall 640 is the upsampling factor, we request lookahead in terms of full rate
    burst_test_2 = tx_ideal.transmit_burst(burst_list_2, 'ONE_BURST', tx_lookahead_samples=lookahead,
                                            debug_return_stage='dsp', repeatable=False)
    _ = tx_real.transmit_burst(burst_list, 'ALL', tx_lookahead_samples=lookahead,
                                debug_return_stage='dsp', repeatable=False)

    assert len(burst_list) == len(burst_list_2) == 4
    # 1. Compare the first transmitted burst
    i_all, q_all = burst_list[0].samples
    i_one, q_one = burst_list_2[0].samples

    assert np.array_equal(i_all, i_one), "I mismatch at first burst"
    assert np.array_equal(q_all, q_one), "Q mismatch at first burst"

    # 2. Compare lookahead against the beginning of the second burst
    assert burst_list_2[0].lookahead_samples is not None
    print(f"Remaining Lookahead: {burst_list_2[0].lookahead_samples[0].size}")
    print(f"Requested lookahead at: {lookahead/10}")
    print(f"Digital group delay at full rate: {tx_ideal.baseband_stage_delay_at_output_rate}")
    print(f"Analog group delay at full rate: {tx_ideal.analog_reconstruction_delay_at_output_rate/10}")
    sum_lookahead = (lookahead/10 + (tx_ideal.baseband_stage_delay_at_output_rate)
                        + (tx_ideal.analog_reconstruction_delay_at_output_rate/10))
    print(f"Sum of requested lookahead: {sum_lookahead}")
    print(f"Ceiling of division by upsampling rate: {np.ceil(sum_lookahead/64)}")
    remain = (np.ceil(sum_lookahead/64) * 64) - (tx_ideal.baseband_stage_delay_at_output_rate)
    print(f"Reaming lookahead, subtracting digital group delay: {remain}")
    assert int(np.ceil(remain)) == (burst_list_2[0].lookahead_samples[0].size)

    i_la, q_la = burst_list_2[0].lookahead_samples
    i_all, q_all = burst_list[1].samples

    lookahead_length = i_la.size

    assert lookahead_length > 0
    assert i_la.size == q_la.size

    # check just the lookahead portion
    assert np.array_equal(i_all[:lookahead_length], i_la), "I lookahead mismatch"
    assert np.array_equal(q_all[:lookahead_length], q_la), "Q lookahead mismatch"

    plot_burst_blocks(burst_list, burst_test_2, sample_rate_division=10, include_lookahead=True)

def test_lookahead_agreeance():
    ss = np.random.SeedSequence(12345)
    Fs2 = tetraConstants.TETRA_TX_SIMULATION_SAMPLE_RATE

    # Create and force calibration for real and ideal transmitter objects
    tx_real = tetraTx.RealTransmitter(ss)
    tx_real.force_calibration()
    tx_ideal = tetraTx.RealTransmitter(ss)
    tx_ideal.force_calibration()

    # Generate logical channels for traffic and control subslot bursts
    pkt_traffic_ch = tetraLch.TCH_4_8(n=4, seed_seq=ss)
    # pkt_control_ch = tetraLch.SCH_HU(seed_seq=ss)

    # Spin up a  burststreambuilder to help with scheduling and generating `BurstBlocks`
    tetra_streamer = tetraStream.BurstStreamBuilder()
    tetra_streamer.schedule_bursts(burst_type=tetraPhy.NormalUplinkBurst,
                                    input_logical_ch=([pkt_traffic_ch, ],),
                                    ms_adj_slot_ramp_bypass=True,
                                    continuous_with_prior_blocks=True,
                                    forced_scheduling=True,
                                    fill_empty_channels=True)

    # Get the scheduled burst and print out the metadata
    burst_list = tetra_streamer.get_scheduled_bursts(return_all_future_bursts=True, increment_time_on_call=False)
    for burst in burst_list:
        print(burst.print_short())

    # Copy the burst for use by the ideal transmitter
    burst_list_2 = copy.deepcopy(burst_list)

    # Transmit the real and ideal bursts:
    _ = tx_ideal.transmit_burst(burst_list_2, 'ONE_BURST', None, repeatable=False, debug_return_stage='dsp')
    _ = tx_real.transmit_burst(burst_list, 'ALL', None, repeatable=False, debug_return_stage='dsp')

    assert len(burst_list) == len(burst_list_2) == 4
    # 1. Compare the first transmitted burst
    i_all, q_all = burst_list[0].samples
    i_one, q_one = burst_list_2[0].samples

    assert np.array_equal(i_all, i_one), "I mismatch at first burst"
    assert np.array_equal(q_all, q_one), "Q mismatch at first burst"

    # 2. Compare lookahead against the beginning of the second burst
    assert burst_list_2[0].lookahead_samples is not None

    i_la, q_la = burst_list_2[0].lookahead_samples
    i_all, q_all = burst_list[1].samples

    lookahead_length = i_la.size

    assert lookahead_length > 0
    assert i_la.size == q_la.size

    # check just the lookahead portion
    assert np.array_equal(i_all[:lookahead_length], i_la), "I lookahead mismatch"
    assert np.array_equal(q_all[:lookahead_length], q_la), "Q lookahead mismatch"

    plot_burst_blocks(burst_list, burst_list_2, sample_rate_division=10, include_lookahead=True)

def test_all_one_burst_numerical_match():
    ss = np.random.SeedSequence(12345)
    Fs2 = tetraConstants.TETRA_TX_SIMULATION_SAMPLE_RATE

    # Create and force calibration for real and ideal transmitter objects
    tx_real = tetraTx.RealTransmitter(ss)
    tx_real.force_calibration()
    tx_ideal = tetraTx.RealTransmitter(ss)
    tx_ideal.force_calibration()

    # Generate logical channels for traffic and control subslot bursts
    pkt_traffic_ch = tetraLch.TCH_4_8(n=4, seed_seq=ss)
    # pkt_control_ch = tetraLch.SCH_HU(seed_seq=ss)

    # Spin up a  burststreambuilder to help with scheduling and generating `BurstBlocks`
    tetra_streamer = tetraStream.BurstStreamBuilder()
    tetra_streamer.schedule_bursts(burst_type=tetraPhy.NormalUplinkBurst,
                                    input_logical_ch=([pkt_traffic_ch, ],),
                                    ms_adj_slot_ramp_bypass=True,
                                    continuous_with_prior_blocks=True,
                                    forced_scheduling=True,
                                    fill_empty_channels=True)

    # Get the scheduled burst and print out the metadata
    burst_list = tetra_streamer.get_scheduled_bursts(return_all_future_bursts=True, increment_time_on_call=False)
    for burst in burst_list:
        print(burst.print_short())

    # Copy the burst for use by the ideal transmitter
    burst_list_2 = copy.deepcopy(burst_list)

    # Transmit the real and ideal bursts
    for index, burst in enumerate(burst_list_2):
        _ = tx_ideal.transmit_burst(burst_list_2, 'ONE_BURST', None, repeatable=False, debug_return_stage='dsp')

    _ = tx_real.transmit_burst(burst_list, 'ALL', None, repeatable=False, debug_return_stage='dsp')

    assert len(burst_list) == len(burst_list_2) == 4

    for index in range(4):
        i_all, q_all = burst_list[index].samples
        i_one, q_one = burst_list_2[index].samples

        assert np.array_equal(i_all, i_one), f"I mismatch at burst {index}"
        assert np.array_equal(q_all, q_one), f"Q mismatch at burst {index}"

    plot_burst_blocks(burst_list, burst_list_2, sample_rate_division=10)

def test_stream_sim():
    # test playground function currently used to test the burstblock streaming architecture
    seed = np.random.SeedSequence(123456)
    tetra_streamer = tetraStream.BurstStreamBuilder()
    pkt_traffic_ch = tetraLch.TCH_4_8(n=4, seed_seq=seed)

    tetra_streamer.schedule_bursts(burst_type=tetraPhy.NormalUplinkBurst,
                                    input_logical_ch=([pkt_traffic_ch],),
                                    ms_adj_slot_ramp_bypass=True,
                                    continuous_with_prior_blocks=True,
                                    forced_scheduling=True,
                                    fill_empty_channels=True)
    pkt_control_ch = tetraLch.SCH_HU(seed)
    tetra_streamer.schedule_bursts(burst_type=tetraPhy.ControlUplink,
                                    input_logical_ch=([pkt_control_ch],),
                                    ms_adj_slot_ramp_bypass=True,
                                    continuous_with_prior_blocks=True,
                                    forced_scheduling=True,
                                    fill_empty_channels=True)
    
    burst_list = tetra_streamer.get_scheduled_bursts(return_all_future_bursts=True, increment_time_on_call=False)
    print()
    for burst in burst_list:
        print(burst.print_short())


    # 1. Confirm lookahead matches
    # 2. Confirm one versus all mode
    # 6. add transmitter handling of segment for analog loop: joining (subslot half symbol removal), then offset compen.
    # 7. Add higher level memory freeze/state recovery code for processes for segment processing

if __name__ == '__main__':
    main()

