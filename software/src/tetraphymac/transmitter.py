"""
transmitter.py provides ideal and realistic non-ideal emulation of the openTETRAphymac hardware implementation.

The basis of the transmitter implementations is a semi-abstract RFTransmitter parent class
that implements inheritied methods which wrap handling of conversion of modulation bits in transmit baseband data and
are public, while leaving abstract private methods to handle baseband processing, dac conversion,
analog reconstruction, etc.

This is done so that an ideal and real implementation can provide differening implementations such as quantized
processing or ideal float processing, non-linearities, and no non-linearities.

The child implementations were designed to be used in the following fashions:
RealTransmitter is designed to support hardware development by allowing for cascaded DSP development
and simulation of EVM, ACPL, time-power ramping masks, wideband noise, etc

IdealTransmitter is designed to generate ideal transmit bursts for testing rcvr software and hardware, and BER and MER
testing.
"""
from abc import ABC, abstractmethod
from typing import Literal

from numpy import complex64, float64, uint8, zeros, \
     int64, concatenate, full, zeros_like, repeat, complex128, pad, sqrt, mean, ceil
from numpy.random import SeedSequence
from numpy.typing import NDArray

from scipy.signal import bessel, sosfilt, sosfilt_zi

from .transciever_devices import RealisticTETRADAC, RealisticTETRAQuadratureMixer
from .tx_rx_utilities import power_ramping_float, \
    power_ramping_quantized, assert_tail_is_zero, oversample_data_quantized, oversample_data_float, \
    OPENTETRAPHYMAC_TX_HW_SSB_MASK, DSPsymmetricFilterStage


from .constants import SUBSLOT_BIT_LENGTH, TX_BB_SAMPLING_FACTOR, TRANSMIT_SIMULATION_SAMPLING_FACTOR, \
                       TETRA_TX_SIMULATION_SAMPLE_RATE, TX_HALFBAND1_FLOAT_COEFFICIENTS, \
                       TX_HALFBAND1_Q17_COEFFICIENTS, TX_HALFBAND2_FLOAT_COEFFICIENTS, \
                       TX_HALFBAND2_Q17_COEFFICIENTS, TX_HALFBAND3_FLOAT_COEFFICIENTS, \
                       TX_HALFBAND3_Q17_COEFFICIENTS, TX_LPF_FLOAT_COEFFICIENTS, TX_LPF_Q17_COEFFICIENTS, \
                       TX_RRC_FLOAT_COEFFICIENTS, TX_RRC_Q17_COEFFICIENTS, TETRA_SYMBOL_RATE
from .modulation import dqpsk_modulator
from .impairments import PhaseNoiseSimulator

VALID_RETURN_STAGE_VALUES = ("baseband", "dac", "tx")  # possible output stages from transmitter.transmitBurst(),
HALF_BASEBAND_SAMPLING_FACTOR = TX_BB_SAMPLING_FACTOR // 2   # Half of the culmative baseband sampling factor
ZOH_DELAY = TRANSMIT_SIMULATION_SAMPLING_FACTOR // 2  # The sample delay arising from using ZOH

# Number of base sample rampe sames used to prepend and post bend burst data to clear FIR memory states
BASE_SAMPLE_RATE_ZERO_FIR_FLUSH_COUNT = 30
# Group delay of the analog processing in band for the tx chain
TX_ANALOG_GROUP_DELAY_AT_640SPS = 126

TX_NONACT_SIGNAL_LEVEL = (10**((-50.0 - 30.0)/20)) * 50

###################################################################################################


class RFTransmitter(ABC):
    """
    RFTransmitter is a base semi-abstract parent class that implements methods to
    accuractely model openTETRAphymac hardware.

    It implements baseband processing, dac conversion, and analog reconstruction, to provide a basis that can be as
    in depth in modeling non-linearities and errors as the child implementation desires.

    Its' primary method is transmit_burst, which converts input modulation bits of a burst and information regarding
    the ramping into output samples that can model non-linearity, quantization effects, and anything else the
    implementation does or does not desire, in the abstract _baseband_processing, _dac_conversion_, and
    _analog_reconstruction methods.

    It is flexible and allows for quantized Q17 stored in int64 or ideal float64 handling of data
    between abstract methods.
    """
    # Random seed sequence atributes
    seed_seq: SeedSequence
    _dac_rng_seed: SeedSequence
    _mixer_rng_seed: SeedSequence

    # Baseband processing stage atributes
    rrc_filter_stage: DSPsymmetricFilterStage
    clean_filter_stage: DSPsymmetricFilterStage
    halfband_1_stage: DSPsymmetricFilterStage
    halfband_2_stage: DSPsymmetricFilterStage
    halfband_3_stage: DSPsymmetricFilterStage

    baseband_stage_delay_output_rate: int
    baseband_stage_output_rate: int

    bessel_filter = bessel(9, 100E3, btype='lowpass', analog=False,
                           fs=float(TETRA_TX_SIMULATION_SAMPLE_RATE), output="sos")
    _q_bessel_state: NDArray[float64]
    _i_bessel_state: NDArray[float64]

    analog_reconstruction_delay_output_rate: int
    analog_reconstruction_output_rate: int

    # Mixer stage atributes
    mixer_stage_delay_output_rate: int
    mixer_stage_output_rate: int
    mixer_stage_gain_db: float

    # VGA stage atributes

    # PA and band filter atributes

    def __init__(self, seed_seq: SeedSequence | None = None):

        if seed_seq is None:
            self.seed_seq = SeedSequence()
        else:
            self.seed_seq = seed_seq
        self._dac_rng_seed, self._mixer_rng_seed = self.seed_seq.spawn(2)

        # Analog reconstruction variables
        self._q_bessel_state = zeros(shape=0, dtype=float64)
        self._i_bessel_state = zeros(shape=0, dtype=float64)
        self.analog_reconstruction_delay_output_rate = TX_ANALOG_GROUP_DELAY_AT_640SPS + ZOH_DELAY
        self.analog_reconstruction_output_rate = TETRA_TX_SIMULATION_SAMPLE_RATE

        # Mixer stage variables
        self.mixer_stage_gain_db = -12.9

    @abstractmethod
    def _baseband_processing(self, symbol_complex_data: NDArray[complex64],
                             burst_ramp_periods: tuple[int, int]
                             ) -> tuple[NDArray[int64 | float64], NDArray[int64 | float64]]:
        """
        Base abstract method that converts modulation bits into symbols, performs upsampling, ramping, and filtering,
        """
        raise NotImplementedError

    @abstractmethod
    def _dac_conversion(self, i_ch: NDArray[int64 | float64], q_ch: NDArray[int64 | float64]
                        ) -> tuple[NDArray[float64], NDArray[float64]]:
        """
        Base abstract method that converts baseband processed data into dac code representation, applying
        non linea
        """
        # DAC bit depth
        # INL/DNL
        # gain and offset errors in I and Q channel DACs
        # cross coupling / isolation of channels
        raise NotImplementedError

    def _analog_reconstruction(self, i_ch: NDArray[float64],
                               q_ch: NDArray[float64],
                               burst_ramp_periods: tuple[int, int]
                               ) -> NDArray[complex128]:
        """
        Takes in DAC codes at rate Rs, converts to real floats with ZOH with
        sampling rate Rif which is x10 more than Rs, then filters with analog reconstruction filter.

        Does not model gain or offset errors, coupling, phase noise or LO leakage
        """
        # 1. ZOH at TRANSMIT_SIMULATION_SAMPLING_FACTOR to the simulation sample rate
        i_float_data = repeat(i_ch, TRANSMIT_SIMULATION_SAMPLING_FACTOR)
        q_float_data = repeat(q_ch, TRANSMIT_SIMULATION_SAMPLING_FACTOR)

        # 2. Perform analog reconstruction filtering
        # Apply filtering to each channel individually
        if self._i_bessel_state.size == 0:
            # Set the initial conditions to zero out the filter state for the first burst
            self._i_bessel_state = zeros_like(sosfilt_zi(self.bessel_filter))
            self._q_bessel_state = zeros_like(sosfilt_zi(self.bessel_filter))
        elif burst_ramp_periods[0] != 0:
            # If we discontunious with previous bursts filter would have rang out, thus reset as well
            self._i_bessel_state.fill(0.0)
            self._q_bessel_state.fill(0.0)

        # If we are not continuous with previous burst then we can pre-pend a pad
        # If we are not continuous with subsequent burst then we can post-pend a pad
        # Pad lengths are just set to 2 symbols
        pad_len = 2 * TRANSMIT_SIMULATION_SAMPLING_FACTOR * TX_BB_SAMPLING_FACTOR
        pads = (0 if burst_ramp_periods[0] == 0 else pad_len, 0 if burst_ramp_periods[1] == 0 else pad_len)
        i_float_data = pad(i_float_data, pads, 'constant', constant_values=(0.0, 0.0))
        q_float_data = pad(q_float_data, pads, 'constant', constant_values=(0.0, 0.0))

        analog_i, self._i_bessel_state = sosfilt(self.bessel_filter, i_float_data, zi=self._i_bessel_state)
        analog_q, self._q_bessel_state = sosfilt(self.bessel_filter, q_float_data, zi=self._q_bessel_state)

        # Discard padding
        delay = self.analog_reconstruction_delay_output_rate

        start = pads[0] + (delay if pads[0] else 0)
        if pads[1]:
            stop = -(pads[1] - delay)
        else:
            stop = None

        analog_i = analog_i[start:stop]
        analog_q = analog_q[start:stop]

        # 3. Convert to complex signal
        bb_signal = zeros_like(analog_i, dtype=complex128)
        bb_signal[:] = (analog_i + 1j*analog_q).astype(complex128)
        return bb_signal

    @abstractmethod
    def _direct_conversion_mixer(self, bb_signal: NDArray[complex128]) -> NDArray[complex128]:
        """
        base abstract method that takes in a bb_signal at the full tetra simulation rate, and applies non-linearities
        to the signal in relation to a direct conversion mixer and returns an RF signal (centered at baseband) with
        those impariments
        """
        # I,Q Channel offset and gain errors and corrections
        # Quadrature error (phase delta from 90 degree difference between channels)
        # Carrier leakage
        # Carrier frequency offset (CFO)
        # phase noise
        raise NotImplementedError

    @abstractmethod
    def force_calibration(self) -> None:
        """
        base abstract method that tells implementations to force all correctable errors to zero using calibration
        coefficents. This doesnt apply to some things like Phase noise AWGN, but more like phase, gain, offset errors,
        and CFO
        """
        raise NotImplementedError

    def _handle_sublot_burst(self, burst_bit_seq: NDArray[uint8], burst_ramp_periods: tuple[int, int],
                             subslot_2_burst_ramp_periods: tuple[int, int] | None = None
                             ) -> tuple[NDArray[int64 | float64], NDArray[int64 | float64]]:
        """
        Helper function used to handle dealing with subslot bursts which require additional processing to stich together
        . This function handles modulating, upsampling, filtering, and power ramping individaully, returning ramped
        i and q channel data that is ready for subsequent handling in transmit_burst.

        :param self: RFTransmitter child implementation
        :param burst_bit_seq: input binary data stored in uint8 array for a burst slot, can be full or subslot burst(s)
        :type burst_bit_seq: NDArray[uint8]
        :param burst_ramp_periods: Stores the length of the start ramp period, and end ramp period in bits
        :type burst_ramp_periods: tuple[int, int]
        :param subslot_2_burst_ramp_periods: Like burst_ramp_periods, but used when a subslot burst in subslot 2 is used
        :type subslot_2_burst_ramp_periods: tuple[int, int] | None
        :return: Returns ramped int64 or float64 data, type dependent on RFTransmitter child implementation, that has
        been modulated, upsampled, filtered, and power ramped.
        :rtype: tuple[NDArray[int64 | float64], NDArray[int64 | float64]]
        """
        null_subslot_index = 0
        # multiple slot bursts or subslot bursts passed
        if burst_bit_seq.shape[1] == SUBSLOT_BIT_LENGTH:
            # Passed 2 sublots for a single burst, acceptable
            # If the blocks are only SUBLOT length, then we are transmitting a single full slot burst
            # Could be of form: [CB, empty], [LB, CB], [empty, CB], or [LB, empty]
            if burst_bit_seq.shape[0] != 2:
                raise ValueError(f"Passed {burst_bit_seq.shape[0]} subslots to transmit,"
                                 f" expected exactly 2 to handle subslot tx")

            # Determine where/if there is a null subslot
            if (burst_bit_seq[0] == 0).all():
                null_subslot_index = 0
                number_of_used_subslots = 1
            elif (burst_bit_seq[1] == 0).all():
                null_subslot_index = 1
                number_of_used_subslots = 1
            else:
                # There are no empty subslots
                number_of_used_subslots = 2

        else:
            raise ValueError(f"Passed {burst_bit_seq.shape[1]} modulation bits,"
                             f" expected 2 subslots of length {(SUBSLOT_BIT_LENGTH)}")

        # Single burst made from 1 to 2 subslots bursts (may have null/empty subslot) with odd number of bits.
        # Therefore we postpend an additional modulation bit to the end of each subslot
        # Because the last symbol is entirely zero, and we simply truncate the burst at the end
        # to only be zero for half a symbol at the ramp-downs of each subslot in order to lineup the timing overall

        # 3. Phase reference is always default since half-slot bursts are noncontinuous

        if number_of_used_subslots == 2 and subslot_2_burst_ramp_periods is not None:
            # we have two subslot bursts to modulate indepedently.
            # must increment the end guard period of the first and second subslot burst to
            # account for the need for the additional modulation bit

            # 4. Modulate the burst bits into 255 symbols
            ssb1_burst_ramp_periods = (burst_ramp_periods[0], burst_ramp_periods[1]+1)
            ssb2_burst_ramp_periods = (subslot_2_burst_ramp_periods[0], subslot_2_burst_ramp_periods[1]+1)
            sbs1_symbol_complex_data = dqpsk_modulator(concatenate((burst_bit_seq[0], zeros(1, dtype=uint8))),
                                                       ssb1_burst_ramp_periods)
            sbs2_symbol_complex_data = dqpsk_modulator(concatenate((burst_bit_seq[1], zeros(1, dtype=uint8))),
                                                       ssb2_burst_ramp_periods)

            # 5. Pass modulated symbols and guard information to baseband processing function
            i_ch_sbs_1, q_ch_sbs_1 = self._baseband_processing(sbs1_symbol_complex_data, ssb1_burst_ramp_periods)
            i_ch_sbs_2, q_ch_sbs_2 = self._baseband_processing(sbs2_symbol_complex_data, ssb2_burst_ramp_periods)

            # concatenate the two subslots, indexing such that the extra tail modulation bits are eliminated
            # verify that the tail does go to zero otherwise we get a discontinuity
            assert_tail_is_zero(i_ch_sbs_1, q_ch_sbs_1, HALF_BASEBAND_SAMPLING_FACTOR)
            assert_tail_is_zero(i_ch_sbs_2, q_ch_sbs_2, HALF_BASEBAND_SAMPLING_FACTOR)

            i_temp_ramp = concatenate((i_ch_sbs_1[:i_ch_sbs_1.size - HALF_BASEBAND_SAMPLING_FACTOR],
                                       i_ch_sbs_2[:i_ch_sbs_2.size - HALF_BASEBAND_SAMPLING_FACTOR]))
            q_temp_ramp = concatenate((q_ch_sbs_1[:q_ch_sbs_1.size - HALF_BASEBAND_SAMPLING_FACTOR],
                                       q_ch_sbs_2[:q_ch_sbs_2.size - HALF_BASEBAND_SAMPLING_FACTOR]))

        elif null_subslot_index == 0 and subslot_2_burst_ramp_periods is not None:
            # First subslot is null burst, while second subslot is real burst
            ssb2_burst_ramp_periods = (subslot_2_burst_ramp_periods[0], subslot_2_burst_ramp_periods[1]+1)
            sbs2_symbol_complex_data = dqpsk_modulator(concatenate((burst_bit_seq[1], zeros(1, dtype=uint8))),
                                                       ssb2_burst_ramp_periods)
            i_ch_sbs_2, q_ch_sbs_2 = self._baseband_processing(sbs2_symbol_complex_data, ssb2_burst_ramp_periods)

            # generate equivalent number of zeros to fill null sublot
            i_ch_sbs_1 = zeros((SUBSLOT_BIT_LENGTH+1)*64, dtype=(int64 if isinstance(self, RealTransmitter)
                                                                 else float64))
            q_ch_sbs_1 = zeros((SUBSLOT_BIT_LENGTH+1)*64, dtype=(int64 if isinstance(self, RealTransmitter)
                                                                 else float64))

            # verify that the tail does go to zero otherwise we get a discontinuity
            assert_tail_is_zero(i_ch_sbs_2, q_ch_sbs_2, HALF_BASEBAND_SAMPLING_FACTOR)

            i_temp_ramp = concatenate((i_ch_sbs_1[:i_ch_sbs_1.size - HALF_BASEBAND_SAMPLING_FACTOR],
                                       i_ch_sbs_2[:i_ch_sbs_2.size - HALF_BASEBAND_SAMPLING_FACTOR]))
            q_temp_ramp = concatenate((q_ch_sbs_1[:q_ch_sbs_1.size - HALF_BASEBAND_SAMPLING_FACTOR],
                                       q_ch_sbs_2[:q_ch_sbs_2.size - HALF_BASEBAND_SAMPLING_FACTOR]))

        elif null_subslot_index == 1:
            # Second subslot is null burst, while first subslot is real burst
            ssb1_burst_ramp_periods = (burst_ramp_periods[0], burst_ramp_periods[1]+1)
            sbs1_symbol_complex_data = dqpsk_modulator(concatenate((burst_bit_seq[0], zeros(1, dtype=uint8))),
                                                       ssb1_burst_ramp_periods)

            i_ch_sbs_1, q_ch_sbs_1 = self._baseband_processing(sbs1_symbol_complex_data, ssb1_burst_ramp_periods)

            # generate equivalent number of zeros to fill null sublot
            i_ch_sbs_2 = zeros((SUBSLOT_BIT_LENGTH+1)*64, dtype=(int64 if isinstance(self, RealTransmitter)
                                                                 else float64))
            q_ch_sbs_2 = zeros((SUBSLOT_BIT_LENGTH+1)*64, dtype=(int64 if isinstance(self, RealTransmitter)
                                                                 else float64))

            # verify that the tail does go to zero otherwise we get a discontinuity
            assert_tail_is_zero(i_ch_sbs_1, q_ch_sbs_1, HALF_BASEBAND_SAMPLING_FACTOR)

            i_temp_ramp = concatenate((i_ch_sbs_1[:i_ch_sbs_1.size - HALF_BASEBAND_SAMPLING_FACTOR],
                                       i_ch_sbs_2[:i_ch_sbs_2.size - HALF_BASEBAND_SAMPLING_FACTOR]))
            q_temp_ramp = concatenate((q_ch_sbs_1[:q_ch_sbs_1.size - HALF_BASEBAND_SAMPLING_FACTOR],
                                       q_ch_sbs_2[:q_ch_sbs_2.size - HALF_BASEBAND_SAMPLING_FACTOR]))

        else:
            raise ValueError("subslot2RampPeriod cannot be None, using the second subslot it is expected"
                             " to represent the bit interval if odd")

        return i_temp_ramp, q_temp_ramp

    def transmit_burst(self, burst_bit_seq: NDArray[uint8], burst_ramp_periods: tuple[int, int],
                       subslot_2_burst_ramp_periods: tuple[int, int] | None = None,
                       debug_return_stage: Literal["baseband"] | Literal["dac"] | Literal["tx"] = "tx"
                       ) -> tuple[NDArray[int64 | float64], NDArray[int64 | float64]] | NDArray[complex128]:
        """
        Performs the process of converting burst modulation bits into transmitted data, including baseband processing,
        DAC conversion, and analog reconstruction

        :param self: RFTransmitter child implementation
        :param burst_bit_seq: input binary data stored in uint8 array for a burst slot, can be full or subslot burst(s)
        :type burst_bit_seq: NDArray[uint8]
        :param burst_ramp_periods: Stores the length of the start ramp period, and end ramp period in bits
        :type burst_ramp_periods: tuple[int, int]
        :param subslot_2_burst_ramp_periods: Like burst_ramp_periods, but used when a subslot burst in subslot 2 is used
        :type subslot_2_burst_ramp_periods: tuple[int, int] | None
        :param debug_return_stage: A string value that allows for early return to capture outputs at
         different internal stages
        :type debug_return_stage: Literal["baseband"] | Literal["dac"] | Literal["tx"]
        :return: Dependant on debug_return_stage, but either returns int64 quantized data directly or float64 data for
         a full "tx" return at the non-debug return end point, representing the baseband signal after transmission
         with nonlinearities and errors as implemented by the RFTransmitter child
        :rtype: tuple[NDArray[int64 | float64], NDArray[int64 | float64]]
        """

        if debug_return_stage not in VALID_RETURN_STAGE_VALUES:
            raise RuntimeError(f"Passed debug return stage for transmitBurst of: {debug_return_stage} invalid,"
                               f" expected value in: {VALID_RETURN_STAGE_VALUES}")

        # 1. Determine handling of input burstbitSequence
        halfslot_state = False

        if burst_bit_seq.ndim == 2:
            halfslot_state = True
        elif burst_bit_seq.ndim == 1:
            # Passed only one full slot burst, acceptable if sufficent number of modulation bits
            if burst_bit_seq.size != (2*SUBSLOT_BIT_LENGTH):
                raise ValueError(f"Passed burstbitSequences of shape: {burst_bit_seq.shape},"
                                 f" invalid number of modulation bits, expected {2*SUBSLOT_BIT_LENGTH}")
        else:
            raise ValueError(f"Passed burstbitSequences of shape: {burst_bit_seq.shape},"
                             f" invalid number of dimensions or invalid number of modulation bits")

        if halfslot_state:
            i_temp_ramp, q_temp_ramp = self._handle_sublot_burst(burst_bit_seq, burst_ramp_periods,
                                                                 subslot_2_burst_ramp_periods)
        else:
            # Full slot burst
            # if we are not ramping up at the start of the burst, then we can assume it is continuous with
            # the previous burst and use the the internal phase reference state
            burst_ramp_state = (burst_ramp_periods[0] != 0, burst_ramp_periods[1] != 0)
            burst_phase_ref = complex64(1 + 0j)

            # 4. Modulate the burst bits into 255 symbols
            input_symbol_complex_data = dqpsk_modulator(burst_bit_seq, burst_ramp_periods, burst_phase_ref)
            # if we ramp down at the end, reset the phase reference for the next burst, if we don't ramp down then
            # it is assumed phase continuous and we set the reference state to the last phase of the burst
            self.phase_reference = input_symbol_complex_data[-1] if not burst_ramp_state[1] else complex64(1 + 0j)

            # 5. Pass modulated symbols and guard information to baseband processing function
            i_temp_ramp, q_temp_ramp = self._baseband_processing(input_symbol_complex_data, burst_ramp_periods)

        if debug_return_stage == "baseband":
            return i_temp_ramp, q_temp_ramp

        # 6. Convert to DAC representation
        i_float, q_float = self._dac_conversion(i_temp_ramp, q_temp_ramp)

        if debug_return_stage == "dac":
            return i_float, q_float
        # 7. Create tx representation

        bb_data = self._analog_reconstruction(i_float, q_float, burst_ramp_periods)

        rf_data = self._direct_conversion_mixer(bb_data)

        return rf_data


###################################################################################################

class RealTransmitter(RFTransmitter):
    """
    Implementation of the parent RFTransmitter base class which uses quantized Q17 data in its' baseband processing
    method and adds in realistic nonlinearities based on the openTETRAphymac hardware design, such as
    dac non-linearity, I, Q channel gain and offset differences, realistic reconstruction filters, and phase noise from
    modulator LO.
    """
    mixer_phase_noise: PhaseNoiseSimulator
    realistic_dac: RealisticTETRADAC
    realistic_mixer: RealisticTETRAQuadratureMixer

    def __init__(self, seed_seq: SeedSequence | None = None):
        super().__init__(seed_seq)

        # Baseband stage variables
        self.rrc_filter_stage = DSPsymmetricFilterStage(TX_RRC_Q17_COEFFICIENTS, 8)
        self.clean_filter_stage = DSPsymmetricFilterStage(TX_LPF_Q17_COEFFICIENTS, 1)
        self.halfband_1_stage = DSPsymmetricFilterStage(TX_HALFBAND1_Q17_COEFFICIENTS, 2)
        self.halfband_2_stage = DSPsymmetricFilterStage(TX_HALFBAND2_Q17_COEFFICIENTS, 2)
        self.halfband_3_stage = DSPsymmetricFilterStage(TX_HALFBAND3_Q17_COEFFICIENTS, 2)

        # Calculating the cumulative delay of the processing stages
        delay = 0.0
        delay += self.rrc_filter_stage.group_delay_input * 64
        delay += self.clean_filter_stage.group_delay_input * 8
        delay += self.halfband_1_stage.group_delay_input * 8
        delay += self.halfband_2_stage.group_delay_input * 4
        delay += self.halfband_3_stage.group_delay_input * 2
        self.baseband_stage_delay_output_rate = int(ceil(delay))
        self.baseband_stage_output_rate = TX_BB_SAMPLING_FACTOR * TETRA_SYMBOL_RATE

        # DAC conversion variables
        self.realistic_dac = RealisticTETRADAC(self._dac_rng_seed,
                                               apply_i_q_error=False,
                                               apply_dac_non_linearities=False)

        # Analog reconstruction variables
        # refer to base class init since analog reconstruction is shared across real and ideal implementations

        # Mixer stage variables
        self.realistic_mixer = RealisticTETRAQuadratureMixer(TETRA_TX_SIMULATION_SAMPLE_RATE,
                                                             OPENTETRAPHYMAC_TX_HW_SSB_MASK,
                                                             self.mixer_stage_gain_db, self._mixer_rng_seed,
                                                             apply_cfo_error=False,
                                                             apply_carrier_leakage=False,
                                                             apply_quadrature_error=False,
                                                             apply_i_q_error=False,
                                                             apply_phase_noise=True)
        self.mixer_stage_delay_output_rate = 0
        self.mixer_stage_output_rate = TETRA_TX_SIMULATION_SAMPLE_RATE
        # VGA stage variables
        # PA stage variables

    def _baseband_processing(self, symbol_complex_data: NDArray[complex64],
                             burst_ramp_periods: tuple[int, int]) -> tuple[NDArray[int64], NDArray[int64]]:
        """
        Docstring for _baseband_processing

        :param self: Description
        :param symbol_complex_data: Description
        :type symbol_complex_data: NDArray[complex64]
        :param burst_ramp_periods: Description
        :type burst_ramp_periods: tuple[int, int]
        :return: Description
        :rtype: tuple[NDArray[int64], NDArray[int64]]
        """
        # 1. Determine if prepending and/or postpending zeros to flush is required
        start_offset = 0
        end_offset = 0
        # 1a. continuous with previous burst consideration:
        if burst_ramp_periods[0] != 0:
            # Since we ramp up, we are not continuous with previous data, and must flush the FIRs with prepended zeros
            insulated_input_data = concatenate((full(shape=BASE_SAMPLE_RATE_ZERO_FIR_FLUSH_COUNT,
                                               fill_value=complex64(1 + 0j), dtype=complex64),
                                               symbol_complex_data))
            start_offset = BASE_SAMPLE_RATE_ZERO_FIR_FLUSH_COUNT

        else:
            insulated_input_data = symbol_complex_data.copy()

        # 1b. continuous with subsequent burst consideration:
        if burst_ramp_periods[1] != 0:
            # Since we ramp down at the end, we are not continuous afterwards and
            # should flush data with postpended zeros
            insulated_input_data = concatenate((insulated_input_data, full(shape=BASE_SAMPLE_RATE_ZERO_FIR_FLUSH_COUNT,
                                               fill_value=symbol_complex_data[-1], dtype=complex64)))
            end_offset = BASE_SAMPLE_RATE_ZERO_FIR_FLUSH_COUNT

        mag = sqrt(insulated_input_data.real[(start_offset): -(end_offset)].astype(float64)**2
                   + insulated_input_data.imag[(start_offset): -(end_offset)].astype(float64)**2)

        max_real = max(insulated_input_data.real[(start_offset): -(end_offset)])
        max_imag = max(insulated_input_data.imag[(start_offset): -(end_offset)])
        max_res = float(max(max_imag, max_real))
        mean_real = mean(insulated_input_data.real[(start_offset): -(end_offset)].astype(float64))
        mean_imag = mean(insulated_input_data.imag[(start_offset): -(end_offset)].astype(float64))
        print("\nPre Quantization - symbol mapper "
              "peak Mag. FS: ", mag.max(), "rms Mag. FS: ", sqrt(mean(mag**2)),
              f"mean real FS: {mean_real}, mean imag. FS: {mean_imag}"
              f"max component value FS: {max_res}")

        base_symbols = oversample_data_quantized(insulated_input_data, 1)

        # 3. Perform RRC filtering
        i_ch, q_ch, valid_length = self.rrc_filter_stage.filter(base_symbols[0], base_symbols[1],
                                                                base_symbols.shape[1], 2)
        # 4. Perform cleanup LPF'ing
        i_ch, q_ch, valid_length = self.clean_filter_stage.filter(i_ch, q_ch, valid_length, 0)
        # 5. Perform x2 upsampling with zero insertions and filter - Part 1
        i_ch, q_ch, valid_length = self.halfband_1_stage.filter(i_ch, q_ch, valid_length, 1)
        # 6. Perform x2 upsampling with zero insertions and filter - Part 2
        i_ch, q_ch, valid_length = self.halfband_2_stage.filter(i_ch, q_ch, valid_length, 1)
        # 7. Perform x2 upsampling with zero insertions and filter - Part 3
        i_ch, q_ch, valid_length = self.halfband_3_stage.filter(i_ch, q_ch, valid_length, 1)

        i_ch = i_ch[:valid_length]
        q_ch = q_ch[:valid_length]

        # 8. Extract useful part of burst
        full_pad_length = int(BASE_SAMPLE_RATE_ZERO_FIR_FLUSH_COUNT*TX_BB_SAMPLING_FACTOR)
        pre_trim = full_pad_length + self.baseband_stage_delay_output_rate if burst_ramp_periods[0] != 0 else 0
        post_trim = full_pad_length - self.baseband_stage_delay_output_rate if burst_ramp_periods[1] != 0 else 0
        if post_trim:
            i_ch = i_ch[pre_trim:-post_trim].copy()
            q_ch = q_ch[pre_trim:-post_trim].copy()
        else:
            i_ch = i_ch[pre_trim:].copy()
            q_ch = q_ch[pre_trim:].copy()

        # 9. Perform ramping on signal
        i_ramped_symbols, q_ramped_symbols = power_ramping_quantized(i_ch.astype(int64), q_ch.astype(int64),
                                                                     burst_ramp_periods)
        start_offset *= 64
        end_offset *= 64
        mag = sqrt(i_ramped_symbols[start_offset: -end_offset].astype(float64)**2
                   + q_ramped_symbols[start_offset: -end_offset].astype(float64)**2)
        max_real = max(i_ramped_symbols[(start_offset): -(end_offset)])
        max_imag = max(q_ramped_symbols[(start_offset): -(end_offset)])
        max_res = float(max(max_imag, max_real)) / (1 << 17)
        mean_real = mean(i_ramped_symbols[(start_offset): -(end_offset)].astype(float64))
        mean_imag = mean(q_ramped_symbols[(start_offset): -(end_offset)].astype(float64))
        print("Output Data "
              "peak Mag. FS: ", mag.max()/(1 << 17), "rms Mag. FS: ", sqrt(mean(mag**2))/(1 << 17),
              f" mean real FS: {mean_real/(1 << 17)}, mean imag. FS: {mean_imag/(1 << 17)}"
              f" max component value FS: {max_res}")
        return i_ramped_symbols, q_ramped_symbols

    def _dac_conversion(self, i_ch: NDArray[int64 | float64], q_ch: NDArray[int64 | float64]
                        ) -> tuple[NDArray[float64], NDArray[float64]]:
        """
        Converts baseband processed data into float representation with realistic dac non-linearity
        """
        # 1. Round Q17 data to 10bits for DAC
        if i_ch.dtype == int64 and q_ch.dtype == int64:
            i_float_data, q_float_data = self.realistic_dac.dac_conversion(i_ch.astype(int64), q_ch.astype(int64))
        else:
            raise ValueError("Data type of i and or q channel is not int64")

        return i_float_data, q_float_data

    def _direct_conversion_mixer(self, bb_signal: NDArray[complex128]) -> NDArray[complex128]:
        """
        Realistic direct conversion mixing, with I,Q channel offsets and gain errors and corrections, quadrature phase
        error and correction, finite carrier leakage, carrier frequency offset, and phase noise
        """
        rf_signal = self.realistic_mixer.upconvert(bb_signal, valid_input_length=bb_signal.size)
        return rf_signal

    def force_calibration(self) -> None:
        """
        Method that tells stages to force all correctable errors to zero using calibration
        coefficents. This doesnt apply to some things like Phase noise AWGN, but more like phase, gain, offset errors,
        and CFO
        """
        # DAC errors
        self.realistic_dac.force_calibration()
        self.realistic_mixer.force_calibration()

###################################################################################################


class IdealTransmitter(RFTransmitter):
    """
    Implementation of the parent RFTransmitter base class which uses non-quantized float data in its'
    baseband processing method and adds very little non-linearities and errors to output transmission.
    However, still uses the same order of filters as its' RealTransmitter alternative
    """

    def __init__(self, seed_seq: SeedSequence | None = None):
        super().__init__(seed_seq)

        # Baseband stage variables
        self.rrc_filter_stage = DSPsymmetricFilterStage(TX_RRC_FLOAT_COEFFICIENTS, 8)
        self.clean_filter_stage = DSPsymmetricFilterStage(TX_LPF_FLOAT_COEFFICIENTS, 1)
        self.halfband_1_stage = DSPsymmetricFilterStage(TX_HALFBAND1_FLOAT_COEFFICIENTS, 2)
        self.halfband_2_stage = DSPsymmetricFilterStage(TX_HALFBAND2_FLOAT_COEFFICIENTS, 2)
        self.halfband_3_stage = DSPsymmetricFilterStage(TX_HALFBAND3_FLOAT_COEFFICIENTS, 2)

        # Calculating the cumulative delay of the processing stages
        delay = 0.0
        delay += self.rrc_filter_stage.group_delay_input * 64
        delay += self.clean_filter_stage.group_delay_input * 8
        delay += self.halfband_1_stage.group_delay_input * 8
        delay += self.halfband_2_stage.group_delay_input * 4
        delay += self.halfband_3_stage.group_delay_input * 2
        self.baseband_stage_delay_output_rate = int(ceil(delay))
        self.baseband_stage_output_rate = TX_BB_SAMPLING_FACTOR * TETRA_SYMBOL_RATE

        # DAC conversion variables
        # No DAC conversion variables

        # Analog reconstruction variables
        # refer to base class init since analog reconstruction is shared across real and ideal implementations

        # Mixer stage variables
        self.mixer_stage_delay_output_rate = 0
        self.mixer_stage_output_rate = TETRA_TX_SIMULATION_SAMPLE_RATE
        # VGA stage variables
        # PA stage variables

    def _baseband_processing(self, symbol_complex_data: NDArray[complex64],
                             burst_ramp_periods: tuple[int, int]) -> tuple[NDArray[float64], NDArray[float64]]:
        """
        Converts modulation bits into symbols, performs upsampling, ramping, and filtering using ideal float data
        """
        # 1. Determine if prepending and/or postpending zeros to flush is required

        # 1a. continuous with previous burst consideration:
        # 1. Determine if prepending and/or postpending zeros to flush is required
        start_offset = 0
        end_offset = 0
        # 1a. continuous with previous burst consideration:
        if burst_ramp_periods[0] != 0:
            # Since we ramp up, we are not continuous with previous data, and must flush the FIRs with prepended zeros
            insulated_input_data = concatenate((full(shape=BASE_SAMPLE_RATE_ZERO_FIR_FLUSH_COUNT,
                                               fill_value=complex64(1 + 0j), dtype=complex64),
                                               symbol_complex_data))
            start_offset = BASE_SAMPLE_RATE_ZERO_FIR_FLUSH_COUNT

        else:
            insulated_input_data = symbol_complex_data.copy()

        # 1b. continuous with subsequent burst consideration:
        if burst_ramp_periods[1] != 0:
            # Since we ramp down at the end, we are not continuous afterwards and
            # should flush data with postpended zeros
            insulated_input_data = concatenate((insulated_input_data, full(shape=BASE_SAMPLE_RATE_ZERO_FIR_FLUSH_COUNT,
                                               fill_value=complex64(1 + 0j), dtype=complex64)))
            end_offset = BASE_SAMPLE_RATE_ZERO_FIR_FLUSH_COUNT

        mag = sqrt(insulated_input_data.real[(start_offset):-(end_offset)].astype(float64)**2
                   + insulated_input_data.imag[(start_offset):-(end_offset)].astype(float64)**2)

        print("\nPre x8 upsampling - symbol mapper ", "peakFS: ", mag.max()/(1), "rmsFS: ", sqrt(mean(mag**2))/(1))

        # 2. Upsample by x8 with zero insertions, and quantize data to Q1.17 fixed format stored in float64
        base_symbols = oversample_data_float(insulated_input_data, 1)

        # 3. Perform RRC filtering
        i_ch, q_ch, valid_length = self.rrc_filter_stage.filter(base_symbols[0], base_symbols[1],
                                                                base_symbols.shape[1], 2)
        # 4. Perform cleanup LPF'ing
        i_ch, q_ch, valid_length = self.clean_filter_stage.filter(i_ch, q_ch, valid_length, 0)
        # 5. Perform x2 upsampling with zero insertions and filter - Part 1
        i_ch, q_ch, valid_length = self.halfband_1_stage.filter(i_ch, q_ch, valid_length, 1)
        # 6. Perform x2 upsampling with zero insertions and filter - Part 2
        i_ch, q_ch, valid_length = self.halfband_2_stage.filter(i_ch, q_ch, valid_length, 1)
        # 7. Perform x2 upsampling with zero insertions and filter - Part 3
        i_ch, q_ch, valid_length = self.halfband_3_stage.filter(i_ch, q_ch, valid_length, 1)

        i_ch = i_ch[:valid_length]
        q_ch = q_ch[:valid_length]

        # 8. Extract useful part of burst
        full_pad_length = int(BASE_SAMPLE_RATE_ZERO_FIR_FLUSH_COUNT*TX_BB_SAMPLING_FACTOR)
        pre_trim = full_pad_length + self.baseband_stage_delay_output_rate if burst_ramp_periods[0] != 0 else 0
        post_trim = full_pad_length - self.baseband_stage_delay_output_rate if burst_ramp_periods[1] != 0 else 0
        if post_trim:
            i_ch = i_ch[pre_trim:-post_trim].copy()
            q_ch = q_ch[pre_trim:-post_trim].copy()
        else:
            i_ch = i_ch[pre_trim:].copy()
            q_ch = q_ch[pre_trim:].copy()

        # 9. Perform ramping on signal
        i_ramped_symbols, q_ramped_symbols = power_ramping_float(i_ch.astype(float64), q_ch.astype(float64),
                                                                 burst_ramp_periods)
        mag = sqrt(i_ramped_symbols.astype(float64)**2 + q_ramped_symbols.astype(float64)**2)
        print("Post ramping ", "peakFS: ", mag.max(), "rmsFS: ", sqrt(mean(mag**2)))

        return i_ramped_symbols, q_ramped_symbols

    def _dac_conversion(self, i_ch: NDArray[int64 | float64], q_ch: NDArray[int64 | float64]
                        ) -> tuple[NDArray[float64], NDArray[float64]]:
        """
        Converts baseband processed data into dac code representation, does not model DAC non linearities however.
        """
        # 1. We have no errors in te ideal form
        i_float_data = i_ch.copy().astype(float64)
        q_float_data = q_ch.copy().astype(float64)

        return i_float_data, q_float_data

    def _direct_conversion_mixer(self, bb_signal: NDArray[complex128]) -> NDArray[complex128]:
        """
        Ideal direct conversion mixer, no CFO, carrier leakage, quadrature error, IQ gain/offset imbalance or
        phase noise.
        """
        rf_signal = bb_signal.copy()
        rf_signal *= 10**(self.mixer_stage_gain_db/20)
        return rf_signal

    def force_calibration(self) -> None:
        """
        For ideal implementation there are no errors we can correction for and "force" a calibration
        """
        pass
