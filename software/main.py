# pylint: skip-file
# flake8: noqa
# type: ignore
# ZT - 2026
import numpy as np
import matplotlib.pyplot as plt
import src.tetraphymac.logical_channels as tetraLch
import src.tetraphymac.physical_channels as tetraPhy
import src.tetraphymac.transmitter as tetraTx
import src.tetraphymac.tx_rx_utilities as tetraUtil
import src.tetraphymac.constants as tetraConstants
import src.tetraphymac.measurements as tetraMeas
import src.tetraphymac.simulation_streaming as tetraStream

np.random.seed(10)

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

def spectrum_and_acpr(yreal, yideal, Fs, window="ones"):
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

def main():

    # Generate burst data
    ss = np.random.SeedSequence(12345)
    tx_real = tetraTx.RealTransmitter(ss)
    #tx_real.force_calibration()
    tetra_streamer = tetraStream.BurstStreamBuilder()
    pkt_traffic_ch = tetraLch.TCH_4_8(n=1, seed_seq=ss)

    tetra_streamer.schedule_bursts(burst_type=tetraPhy.NormalUplinkBurst,
                                    input_logical_ch=([pkt_traffic_ch],),
                                    ms_adj_slot_ramp_bypass=True,
                                    continuous_with_prior_blocks=True,
                                    forced_scheduling=True,
                                    fill_empty_channels=True)
    
    burst_list = tetra_streamer.get_scheduled_bursts(return_all_future_bursts=True, increment_time_on_call=False)
    for burst in burst_list:
        print(burst.print_short())

    output_burst = tx_real.transmit_burst(burst_list, 'ALL', None)
    for burst in output_burst:
        print(burst.print_short())

    I_real, Q_real = output_burst[0].samples
    scale = float((1 << 17))
    I_real = I_real.astype(np.float32) / scale
    Q_real = Q_real.astype(np.float32) / scale
    y_real = (I_real) + 1.0j*(Q_real)
    
    Fs2 = tetraConstants.TETRA_TX_SIMULATION_SAMPLE_RATE
    
    # # Envelope comparison
    power_envelope(y_real, None, Fs2, True)



def test():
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

    print()
    for burst in burst_list:
        print(burst)

    # 1. Finish tests for transmitter verification functions
    # 2. Add segment detection code and tests
    # 4. add lookahead calculation snippet and code
    # 5. add transmitter handling of segment for digital loop: flush removal (subslot bit addition)
    # 6. add transmitter handling of segment for analog loop: joining (subslot half symbol removal), then offset compen.
    # 7. Add higher level memory freeze/state recovery code for processes for segment processing

if __name__ == '__main__':
    main()
    