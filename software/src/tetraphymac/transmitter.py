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
from copy import deepcopy

from numpy import complex64, float64, zeros, uint8, \
     int64, concatenate, full, repeat, complex128, pad, ceil
from numpy.random import SeedSequence
from numpy.typing import NDArray

from scipy.signal import bessel, sosfilt

from .transciever_devices import RealisticTETRADAC, RealisticTETRAQuadratureMixer
from .simulation_streaming import BurstBlock, BurstBlockMetadata, \
     identify_null_burst_block_list_periods, validate_burst_block_list_continuity, \
     validate_burst_block_list_ordering, insert_null_bursts_into_burst_block_list, \
     find_analog_digital_processing_segments_in_burst_list

from .tx_rx_utilities import power_ramping_float, \
    power_ramping_quantized, oversample_data_quantized, oversample_data_float, \
    OPENTETRAPHYMAC_TX_HW_SSB_MASK, DSPsymmetricFilterStage


from .constants import TX_BB_SAMPLING_FACTOR, TRANSMIT_SIMULATION_SAMPLING_FACTOR, \
                       TETRA_TX_SIMULATION_SAMPLE_RATE, TX_HALFBAND1_FLOAT_COEFFICIENTS, \
                       TX_HALFBAND1_Q17_COEFFICIENTS, TX_HALFBAND2_FLOAT_COEFFICIENTS, \
                       TX_HALFBAND2_Q17_COEFFICIENTS, TX_HALFBAND3_FLOAT_COEFFICIENTS, \
                       TX_HALFBAND3_Q17_COEFFICIENTS, TX_LPF_FLOAT_COEFFICIENTS, TX_LPF_Q17_COEFFICIENTS, \
                       TX_RRC_FLOAT_COEFFICIENTS, TX_RRC_Q17_COEFFICIENTS, TETRA_SYMBOL_RATE, StreamPosition, \
                       TIMESLOT_SYMBOL_LENGTH, TIMESLOT_SUBSLOT_LENGTH, SUBSLOT_SAMPLE_LENGTH_SIM_RATE
from .modulation import dqpsk_modulator
from .impairments import PhaseNoiseSimulator

VALID_RETURN_STAGE_VALUES = ('dsp', 'baseband', 'mixer')  # possible output stages
HALF_BASEBAND_SAMPLING_FACTOR = TX_BB_SAMPLING_FACTOR // 2   # Half of the culmative baseband sampling factor
ZOH_DELAY = TRANSMIT_SIMULATION_SAMPLING_FACTOR // 2  # The sample delay arising from using ZOH

# Number of base sample rampe sames used to prepend and post bend burst data to clear FIR memory states
BASE_SAMPLE_RATE_ZERO_FIR_FLUSH_COUNT = 30
# Group delay of the analog processing in band for the tx chain
TX_ANALOG_GROUP_DELAY_AT_640SPS = 126

TX_NONACT_SIGNAL_LEVEL = (10**((-50.0 - 30.0)/20)) * 50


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
    # Random seed sequence attributes
    seed_seq: SeedSequence
    _dac_rng_seed: SeedSequence
    _mixer_rng_seed: SeedSequence

    # Modulation stage attributes
    phase_ref: complex64
    _phase_ref_save: complex64

    # Baseband processing stage attributes
    rrc_filter_stage: DSPsymmetricFilterStage
    clean_filter_stage: DSPsymmetricFilterStage
    halfband_1_stage: DSPsymmetricFilterStage
    halfband_2_stage: DSPsymmetricFilterStage
    halfband_3_stage: DSPsymmetricFilterStage

    baseband_stage_delay_at_output_rate: int
    baseband_stage_output_rate: int

    bessel_filter = bessel(9, 100E3, btype='lowpass', analog=False,
                           fs=float(TETRA_TX_SIMULATION_SAMPLE_RATE), output="sos")
    _q_bessel_state: NDArray[float64]
    _i_bessel_state: NDArray[float64]

    analog_reconstruction_delay_at_output_rate: int
    analog_reconstruction_output_rate: int

    # Mixer stage attributes
    mixer_stage_delay_output_rate: float
    mixer_stage_output_rate: int
    mixer_stage_gain_db: float

    # VGA stage attributes

    # PA and band filter attributes

    # Output and overall attributes
    # How many samples of delay from processing in total, at the output sample
    # rate in float representation
    total_delay_at_output_rate: float
    # The last transmitted burst important attributes are stored in a metadata
    # dataclass for easy frozen accesss, used to confirm continuity
    previous_tx_burst: BurstBlockMetadata | None
    _previous_tx_burst_save: BurstBlockMetadata | None

    def save_state(self) -> None:
        self._phase_ref_save = self.phase_ref
        self._i_bessel_state_save = self._i_bessel_state.copy()
        self._q_bessel_state_save = self._q_bessel_state.copy()

        self._previous_tx_burst_save = deepcopy(self.previous_tx_burst)

        # Shared digital dsp stages
        self.rrc_filter_stage.save_state()
        self.clean_filter_stage.save_state()
        self.halfband_1_stage.save_state()
        self.halfband_2_stage.save_state()
        self.halfband_3_stage.save_state()

    def restore_state(self) -> None:
        self.phase_ref = self._phase_ref_save
        self._i_bessel_state = self._i_bessel_state_save.copy()
        self._q_bessel_state = self._q_bessel_state_save.copy()

        self.previous_tx_burst = deepcopy(self._previous_tx_burst_save)

        # Shared digital dsp stages
        self.rrc_filter_stage.restore_state()
        self.clean_filter_stage.restore_state()
        self.halfband_1_stage.restore_state()
        self.halfband_2_stage.restore_state()
        self.halfband_3_stage.restore_state()

    @staticmethod
    def _modulate_burst_block(burst_block: BurstBlock,
                              phase_ref: complex64) -> tuple[NDArray[complex64], tuple[int, int]]:
        if burst_block.modulation_bits.size == 0:
            raise ValueError("Passed `BurstBlock` has unfilled modulation bits")

        burst_bit_seq = burst_block.modulation_bits
        burst_ramp_periods = (burst_block.burst.start_ramp_period, burst_block.burst.end_ramp_period)

        # Handle subslot modulation bit padding
        if burst_block.subslot_burst:
            burst_bit_seq = concatenate((burst_bit_seq, zeros(1, dtype=uint8)))
            burst_ramp_periods = (burst_ramp_periods[0], burst_ramp_periods[1]+1)

        mod_symbols = dqpsk_modulator(burst_bit_seq, burst_ramp_periods, phase_ref)

        return mod_symbols, burst_ramp_periods

    def __init__(self, seed_seq: SeedSequence | None = None):

        if seed_seq is None:
            self.seed_seq = SeedSequence()
        else:
            self.seed_seq = seed_seq
        self._dac_rng_seed, self._mixer_rng_seed = self.seed_seq.spawn(2)

        # Analog reconstruction variables
        self._q_bessel_state = zeros(shape=0, dtype=float64)
        self._i_bessel_state = zeros(shape=0, dtype=float64)
        self._i_bessel_state_save = zeros(shape=0, dtype=float64)
        self._q_bessel_state_save = zeros(shape=0, dtype=float64)

        self.analog_reconstruction_delay_at_output_rate = int(TX_ANALOG_GROUP_DELAY_AT_640SPS + ZOH_DELAY)
        self.analog_reconstruction_output_rate = TX_BB_SAMPLING_FACTOR * TRANSMIT_SIMULATION_SAMPLING_FACTOR

        # Mixer stage variables
        self.mixer_stage_gain_db = -12.9

        self.previous_tx_burst = None
        self._previous_tx_burst_save = None

        self.phase_ref = complex64(1 + 0j)
        self._phase_ref_save = complex64(1 + 0j)

    @abstractmethod
    def _baseband_processing(self, symbol_complex_data: NDArray[complex64],
                             burst_ramp_periods: tuple[int, int],
                             prepend_flush: bool,
                             append_flush: bool,
                             lookahead_length: int | None = None,
                             repeatable: bool = False,
                             subslot_burst: bool = False) -> tuple[NDArray[int64 | float64], NDArray[int64 | float64]]:
        """
        Base abstract method that converts modulation bits into symbols, performs upsampling, ramping, and filtering,
        """
        raise NotImplementedError

    @abstractmethod
    def _dac_conversion(self, i_ch: NDArray[int64 | float64], q_ch: NDArray[int64 | float64],
                        lookahead_length: int | None = None) -> tuple[NDArray[float64], NDArray[float64]]:
        """
        Base abstract method that converts baseband processed data into dac code representation, applying
        non linearities
        """
        # DAC bit depth
        # INL/DNL
        # gain and offset errors in I and Q channel DACs
        # cross coupling / isolation of channels
        raise NotImplementedError

    def _analog_reconstruction(self, i_ch: NDArray[float64],
                               q_ch: NDArray[float64],
                               prepend_flush: bool,
                               append_flush: bool,
                               lookahead_length: int | None = None) -> NDArray[complex128]:
        """
        Takes in DAC codes at rate Rs, converts to real floats with ZOH with
        sampling rate Rif which is x10 more than Rs, then filters with analog reconstruction filter.

        Does not model gain or offset errors, coupling, phase noise or LO leakage
        """
        if lookahead_length is None:
            lookahead_length = 0

        if i_ch.size != q_ch.size:
            raise ValueError(f"Expected i_ch: {i_ch.size} and q_ch: {q_ch.size} to match")

        if lookahead_length < 0 or lookahead_length >= i_ch.size:
            raise ValueError(f"Invalid lookahead length: {lookahead_length}, for input size: {i_ch.size}")

        if append_flush and lookahead_length:
            raise ValueError("Cannot append flush when also provided lookahead segment")

        factor = TRANSMIT_SIMULATION_SAMPLING_FACTOR

        # Length at DAC/Baseband rate (x10 less than output rate)
        valid_input_length = i_ch.size - lookahead_length

        # 1. ZOH at TRANSMIT_SIMULATION_SAMPLING_FACTOR up to the simulation sample rate
        i_float_data = repeat(i_ch, factor)
        q_float_data = repeat(q_ch, factor)

        # Lengths at simulation/output rate
        valid_output_length = valid_input_length * factor
        output_length = i_ch.size * factor

        # 2. Init filter state if required
        n_sections = self.bessel_filter.shape[0]
        if self._i_bessel_state.size == 0:
            # Set the initial conditions to zero out the filter state for the first burst
            self._i_bessel_state = zeros((n_sections, 2), dtype=float64)
            self._q_bessel_state = zeros((n_sections, 2), dtype=float64)

        # 3. Perform padding as required
        pad_length = 2 * TX_BB_SAMPLING_FACTOR * factor
        prepend_length = pad_length if prepend_flush else 0
        append_length = pad_length if append_flush else 0
        pads = (prepend_length, append_length)

        if prepend_flush:
            self._i_bessel_state.fill(0.0)
            self._q_bessel_state.fill(0.0)

        i_float_data = pad(i_float_data, pads, 'constant', constant_values=(i_ch[0], i_ch[-1]))
        q_float_data = pad(q_float_data, pads, 'constant', constant_values=(q_ch[0], q_ch[-1]))

        # 4. Perform filtering
        valid_end = prepend_length + valid_output_length
        avail_lookahead = i_float_data.size - valid_end

        if avail_lookahead < self.analog_reconstruction_output_rate:
            raise ValueError("Insufficient analog lookahead for delay compensation: " +
                             f"need {self.analog_reconstruction_output_rate}, got {avail_lookahead} samples")

        # 5. Filter non-lookahead portions of input data, saving the state
        i_valid, i_state = sosfilt(self.bessel_filter, i_float_data[:valid_end], zi=self._i_bessel_state)
        q_valid, q_state = sosfilt(self.bessel_filter, q_float_data[:valid_end], zi=self._q_bessel_state)

        # 6. Filter the lookahead portion, but dont commit its' ending state
        if avail_lookahead:
            i_lookahead, _ = sosfilt(self.bessel_filter, i_float_data[valid_end:], zi=i_state)
            q_lookahead, _ = sosfilt(self.bessel_filter, q_float_data[valid_end:], zi=q_state,)
            i_filtered = concatenate((i_valid, i_lookahead))
            q_filtered = concatenate((q_valid, q_lookahead))
        else:
            i_filtered = i_valid
            q_filtered = q_valid

        # Commit only the state we saved at end of the valid segment before lookahead
        self._i_bessel_state = i_state
        self._q_bessel_state = q_state

        # 7. Remove prepend and compensate for the analog delay
        output_start = prepend_length + self.analog_reconstruction_output_rate
        valid_output_end = valid_end + self.analog_reconstruction_output_rate

        if append_flush:
            output_end = valid_output_end
        else:
            output_end = prepend_length + output_length

        i_out = i_filtered[output_start:output_end]
        q_out = q_filtered[output_start:output_end]

        # 8. Combine the I and Q channels
        return (i_out + 1j * q_out).astype(complex128)

    @abstractmethod
    def _direct_upconversion_mixer(self, bb_signal: NDArray[complex128],
                                   lookahead_length: int | None = None) -> NDArray[complex128]:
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
    def _null_advance_mixer(self, n_subslots: int) -> None:
        """
        base abstract method that advances a transmitter implementations mixer by `n_subslots` if it is present
        """
        raise NotImplementedError

    @abstractmethod
    def force_calibration(self) -> None:
        """
        base abstract method that tells implementations to force all correctable errors to zero using calibration
        coefficents. This doesnt apply to some things like Phase noise AWGN, but more like phase, gain, offset errors,
        and CFO
        """
        raise NotImplementedError

    @staticmethod
    def _get_target_and_lookahead_list_indices(scheduled_burst_blocks_tx: list[BurstBlock],
                                               tx_mode: Literal['ONE_BURST']
                                               | Literal['ALL']) -> tuple[int, int]:
        """
        Returns the start and end indices inclusive of the subsection of `scheduled_burst_blocks_tx` to transmit.

        In `ONE_BURST` mode, selects the first untransmitted `BurstBlock` regardless of its duration.

        In `ALL` mode, if the final supplied `BurstBlock` is START or MIDDLE and it is excluded from the selected
        subsection and reserved for lookahead.
        """
        target_block_burst_index_start = -1
        target_block_burst_index_end = -1
        # 1. Iterate over the burst blocks containted within `scheduled_burst_blocks_tx` list to find the starting
        # index for the first block to transmit, i.e. caller may pass a list that already has tx'd burst blocks at start
        for index, block in enumerate(scheduled_burst_blocks_tx):
            if not block.has_samples:
                # 1a. If a burst does not have samples is has not been tx'd, therefore this is our start
                # and it is also the `target_block_burst_index_end` end inclusive index for the `tx_mode` : 'ONE_BURST'
                target_block_burst_index_start = index
                target_block_burst_index_end = index
                if block.stream_position in (StreamPosition.START_BURST, StreamPosition.MIDDLE_BURST):
                    # 1b. The starting block is either start or middle type continuity burst, need to check if a
                    # subsequent burst block was passed in the list to provide data for continuous block streaming
                    if index + 1 >= len(scheduled_burst_blocks_tx):
                        # 1b_1. No subsequent burst block was passed therefore there is insufficent blocks provided to
                        # allow for continuous burst block streaming
                        raise ValueError("Insufficent Burst Blocks Provided For Streaming Error" +
                                         " No subsequent block was passed")
                break

        # 2. Check to confirm that we were able to find a `BurstBlock` within the list in the first place to transmit
        # regardless of `tx_mode`
        if target_block_burst_index_start == -1:
            raise ValueError("Couldn't find a `BurstBlock` within list to transmit")

        # 3. Check to confirm that any subsequent `BurstBlock` within the list has NOT been transmitted,
        # this assumes that the list has been ordered already
        if any(block.has_samples for block in scheduled_burst_blocks_tx[target_block_burst_index_start:]):
            raise ValueError("Untransmitted Burst Blocks Followed By TransmittedBurstBlocks")

        # 4. If we are in `tx_mode` : 'ALL', we need to find the index of the last burst to transmit and do some checks
        if tx_mode == 'ALL':
            target_block_burst_index_end = len(scheduled_burst_blocks_tx) - 1

            # 4a. Validate the continuity of `BurstBlock`'s within the subsection chosen, i.e. cannot have middle_start
            # etc, however, starting with middle, or end, OR ending with middle or start, is completely valid
            validate_burst_block_list_continuity(scheduled_burst_blocks_tx[target_block_burst_index_start:
                                                                           target_block_burst_index_end+1])

            # 4b. If the last block included in the transmit section has continuity that requires lookahead, i.e.,
            # middle or start burst, we must reserve it and not tranmsit it yet
            if scheduled_burst_blocks_tx[target_block_burst_index_end].stream_position in (StreamPosition.START_BURST,
                                                                                           StreamPosition.MIDDLE_BURST):
                # if the last burst is start or middle we cannot include those in transmission as there would be no
                # lookahead for it to allow for continuous block burst streaming, note because we checked that the
                # to be tx'd section has correct continuity, we can simply back index off by 1 here without checking
                target_block_burst_index_end -= 1

        elif tx_mode == 'ONE_BURST':
            # Unlike in the 'ALL' mode section, we do not need to check continuity within a section of burst blocks
            # however, we do need to ensure continuity with the lookahead block if it is present
            # this check is already include in the 'ALL' section since we only truncate the lookahead after continuity
            # checks
            validate_burst_block_list_continuity(scheduled_burst_blocks_tx[target_block_burst_index_start:
                                                                           target_block_burst_index_end+2])
        return (target_block_burst_index_start, target_block_burst_index_end)

    @staticmethod
    def _validate_previous_burst_continuity(previous_tx_burst: BurstBlockMetadata | None,
                                            first_tx_burst: BurstBlock) -> tuple[bool, bool]:
        digital_prepend_flush_flag = False
        analog_prepend_flush_flag = True

        # `digital_prepend_flush_flag` says, if the preceeding burst is contiguous in time, i.e. no time gap, AND
        # the burst is continous in type with `first_burst_tx`, i.e. prev: START | first: MIDDLE or END, etc
        if previous_tx_burst is None:
            if first_tx_burst.stream_position in (StreamPosition.MIDDLE_BURST, StreamPosition.END_BURST):
                raise ValueError  # Expected previous tx burst for continuity with current tx burst
            else:
                digital_prepend_flush_flag = True
        else:
            time_gap = first_tx_burst.start_time - previous_tx_burst.end_time
            if previous_tx_burst.stream_position in (StreamPosition.MIDDLE_BURST, StreamPosition.START_BURST):
                if first_tx_burst.stream_position in (StreamPosition.MIDDLE_BURST, StreamPosition.END_BURST):
                    if time_gap != 0:
                        raise ValueError  # Expected no time gap between continuous transmission `BurstBlock`'s
                else:
                    if 0 <= time_gap < TIMESLOT_SUBSLOT_LENGTH:
                        raise ValueError  # Expected a time gap of atleast 1 timeslots between discontinuous tx bursts
                    else:
                        digital_prepend_flush_flag = True
            else:
                if first_tx_burst.stream_position in (StreamPosition.MIDDLE_BURST, StreamPosition.END_BURST):
                    raise ValueError  # Expected preceeding tx `BurstBlock` to be up type START or MIDDLE
                else:
                    digital_prepend_flush_flag = True

        if previous_tx_burst is not None:
            # Analog flush flag just says did we have a preceeding burst that was contiguous in time, regardless of
            # burst continuity, i.e. previous burst was SSN2 or isolated burst type or end type, as long as there is
            # no time gap with the `first_tx_burst`, then no flush is required
            if (not previous_tx_burst.null_burst and previous_tx_burst.end_time == first_tx_burst.start_time):
                analog_prepend_flush_flag = False

        return digital_prepend_flush_flag, analog_prepend_flush_flag

    def transmit_burst(self, scheduled_burst_blocks_tx: list[BurstBlock],
                       tx_mode: Literal['ONE_BURST'] | Literal['ALL'],
                       tx_lookahead_samples: int | float | None = None,
                       debug_return_stage:  Literal['dsp'] | Literal['baseband']
                       | Literal['mixer'] = 'mixer',
                       repeatable: bool = False
                       ) -> list[BurstBlock]:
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
        # 0. Check input arguments
        if tx_mode not in ('ONE_BURST', 'ALL'):
            raise ValueError(f"Invalid passed `tx_mode` got:{tx_mode}, expected ONE_BURST or ALL")

        if debug_return_stage not in VALID_RETURN_STAGE_VALUES:
            raise ValueError(f"Invalid passed `debug_return_stage` got: {debug_return_stage}, expected" +
                             f" one of {VALID_RETURN_STAGE_VALUES}")

        if tx_lookahead_samples is not None and tx_lookahead_samples < 0:
            raise ValueError("Invalid passed `tx_lookhead_samples` value, cannot be negative")

        if not scheduled_burst_blocks_tx:
            raise ValueError("Passed 'scheduled_burst_blocks_tx' is empty, unexpected behaviour")

        # 1. Calculate and check the number of lookahead samples required at base sample rate
        delay = self.total_delay_at_output_rate
        delay += 0 if tx_lookahead_samples is None else tx_lookahead_samples
        delay /= (TX_BB_SAMPLING_FACTOR * TRANSMIT_SIMULATION_SAMPLING_FACTOR)
        lookahead_samples_at_base_rate = int(ceil(delay))

        if lookahead_samples_at_base_rate >= TIMESLOT_SYMBOL_LENGTH / 2:
            raise ValueError(f"The passed lookahead length at output rate was: {tx_lookahead_samples}"
                             ", combined with the internal transmitter delay to total lookahead length at base rate"
                             f" is {lookahead_samples_at_base_rate}, which is greater than 1/2 timeslot:"
                             f" {TIMESLOT_SYMBOL_LENGTH / 2} which is not supported in openTETRAphymac")

        # 2. Determine which burst(s) in `scheduled_burst_blocks_tx` to use, and check continuity.
        # 2a. First confirm list is ordered, Note that `scheduled_burst_blocks_tx` is expected to be an ordered list,
        # typical output is from `BurstStreamBuilder``, but technically possible for caller to self-construct one.
        validate_burst_block_list_ordering(scheduled_burst_blocks_tx)

        # 2b. Determine which `BurstBlock`'s to use,  this also checks to ensure within the to-be-transmitted section
        # returned by the indicies, that the resulting bursts have correct continuity in time and `StreamPosition`
        # i.e. middle-end not middle-start sections.
        start_index_inclusive, end_index_inclusive = \
            self._get_target_and_lookahead_list_indices(scheduled_burst_blocks_tx, tx_mode)

        tx_burst_blocks = scheduled_burst_blocks_tx[start_index_inclusive:end_index_inclusive+1]
        first_tx_burst = tx_burst_blocks[0]
        lookahead_burst: BurstBlock | None = None

        # The following checks enforce that the lookahead burst is time contiguous, active (non-null burst)
        if end_index_inclusive + 1 < len(scheduled_burst_blocks_tx):
            if scheduled_burst_blocks_tx[end_index_inclusive+1].start_time == tx_burst_blocks[-1].end_time:
                if not scheduled_burst_blocks_tx[end_index_inclusive+1].null_burst:
                    lookahead_burst = scheduled_burst_blocks_tx[end_index_inclusive+1]

        # 3. Perform validation of boundaries of transmission section
        # 3a. Check to ensure no overlap or backwards transmission w.r.t. to `previous_tx_burst`
        if self.previous_tx_burst is not None:
            # Check for backwards tx w.r.t. to `previous_tx_burst`
            if first_tx_burst.start_time < self.previous_tx_burst.start_time:
                raise ValueError("Backwards transmission not supported")

            # Check for full-timeslot tx burst overlap w.r.t. `previous_tx_burst`
            if self.previous_tx_burst.start_time < first_tx_burst.start_time < self.previous_tx_burst.end_time:
                raise ValueError("Partial overlap with previous transmission, not supported")

        # 3b. Check the regular burst block continuity with preceeding burst, and identify digital and analog flushes
        # The time-rule is we cannot instantly ramp down from a continuous middle-type burst despite it technically
        # being possible in code, it would not be feasible/tolerable in RF hw (spectral splatter), hence there must be
        # atleast 1 timeslot between discontinuous tx's, whose preceeding tx was cutoff.
        digital_prepend_flush_flag, analog_prepend_flush_flag = \
            self._validate_previous_burst_continuity(self.previous_tx_burst, first_tx_burst)

        # 4. Identify any null periods in the `scheduled_burst_blocks` and insert them
        previous_end_time = None
        if self.previous_tx_burst is not None:
            if self.previous_tx_burst.end_time <= first_tx_burst.start_time:
                previous_end_time = self.previous_tx_burst.end_time

        null_burst_periods = identify_null_burst_block_list_periods(tx_burst_blocks,
                                                                    previous_burst_end_time=previous_end_time)
        tx_burst_blocks = insert_null_bursts_into_burst_block_list(tx_burst_blocks, null_burst_periods)

        # 5. Identify continuous / isolated tx segments within `scheduled_burst_blocks`
        digital_segments, analog_segments = \
            find_analog_digital_processing_segments_in_burst_list(tx_burst_blocks, digital_prepend_flush_flag,
                                                                  analog_prepend_flush_flag, lookahead_burst)

        # Save state before processing digitally if in repeatable mode
        if repeatable:
            self.save_state()

        # 6. Process digital segments
        for digital_segment in digital_segments:
            start_index, end_index, prepend_flush, append_flush = digital_segment

            # 6a. Determine initial phase reference
            if prepend_flush:
                # Reset the phase since we have digital flush
                phase_ref = complex64(1 + 0j)
            else:
                # Used phase reference state saved because no digital flush
                phase_ref = self.phase_ref

            segment_modulation_symbols: list[NDArray[complex64]] = []
            burst_ramp_periods = (0, 0)
            # 6b. Modulate individual bursts within the digital segment
            for index in range(start_index, end_index+1):
                # Extract the burst bit sequence and the ramp periods for the specific burst block
                burst_block = tx_burst_blocks[index]
                mod_symbols, burst_ramp_periods = self._modulate_burst_block(burst_block, phase_ref)
                phase_ref = mod_symbols[-1]

                # Store modulation symbols and clear previous lookahead
                burst_block.modulation_symbols = mod_symbols
                burst_block.lookahead_modulation_symbols = None
                burst_block.lookahead_samples = None

                segment_modulation_symbols.append(mod_symbols)

            # 6c. Fetch segment ramp periods and committed phase ref
            # Because we process subslot bursts sometimes, we need to not fetch the ramp period from meta data,
            # that way in base band processing we account for subslot burst ramping being different
            segment_ramp_periods = (tx_burst_blocks[start_index].burst.start_ramp_period, burst_ramp_periods[1])

            if append_flush:
                commited_phase_ref = complex64(1 + 0j)
            else:
                commited_phase_ref = phase_ref

            # 6d. Handle continuous modulation lookahead
            segment_lookahead_length = 0
            if not append_flush:
                if lookahead_burst is None:
                    raise ValueError("Continuous digital segment without lookahead burst, unexpected")

                # Phase ref is always going to be based on the last symbol because this lookahead is continuous
                lookahead_mod_symbols, _ = self._modulate_burst_block(lookahead_burst, phase_ref)

                # Retain only required modulation lookahead
                lookahead_mod_symbols = lookahead_mod_symbols[:lookahead_samples_at_base_rate]
                segment_lookahead_length = lookahead_mod_symbols.size

                # Attach lookahead modulation symbols to last block
                tx_burst_blocks[end_index].lookahead_modulation_symbols = lookahead_mod_symbols

                segment_modulation_symbols.append(lookahead_mod_symbols)

            segment_symbols = concatenate(segment_modulation_symbols)

            # 6e. Perform digital baseband processing
            i_ch, q_ch = self._baseband_processing(segment_symbols, segment_ramp_periods,
                                                   prepend_flush, append_flush, segment_lookahead_length,
                                                   subslot_burst=tx_burst_blocks[start_index].subslot_burst)

            self.phase_ref = commited_phase_ref

            # 6f. Distrubute the resulting samples amongst the `BurstBlock`'s
            sample_offset = 0

            for index in range(start_index, end_index+1):
                burst_block = tx_burst_blocks[index]

                samples_per_burst = (burst_block.duration * TIMESLOT_SYMBOL_LENGTH * TX_BB_SAMPLING_FACTOR) // 2

                sample_end = sample_offset + samples_per_burst
                if sample_end > i_ch.size or sample_end > q_ch.size:
                    raise RuntimeError("Insufficient baseband samples for `BurstBlock`")

                burst_block.samples = \
                    (i_ch[sample_offset:sample_end], q_ch[sample_offset:sample_end])  # type: ignore

                sample_offset = sample_end

            # Store the rest of valid digital lookahead
            if not append_flush:
                tx_burst_blocks[end_index].lookahead_samples = \
                    (i_ch[sample_offset:], q_ch[sample_offset:])  # type: ignore

        # 6g. Handle lookahead when it is not-continuous digitally (but is analog contiuous)
        if lookahead_burst is not None:
            if digital_segments[-1][3]:
                # Modulate bits and get ramp periods (care to handle subslot burst ramps)
                lookahead_mod_symbols, lookahead_ramp_periods = self._modulate_burst_block(lookahead_burst,
                                                                                           complex64(1 + 0j))
                # Store required modulation lookahead
                tx_burst_blocks[-1].lookahead_modulation_symbols = \
                    lookahead_mod_symbols[:lookahead_samples_at_base_rate]

                # Process independent lookahead without modifying FIR state
                i_ch, q_ch = self._baseband_processing(lookahead_mod_symbols, lookahead_ramp_periods,
                                                       prepend_flush=True, append_flush=True, repeatable=True,
                                                       subslot_burst=lookahead_burst.subslot_burst)

                # Determine physical duration of lookahead burst
                lookahead_burst_length = (lookahead_burst.duration * TIMESLOT_SYMBOL_LENGTH
                                          * TX_BB_SAMPLING_FACTOR) // 2

                # Determine remaining lookahead after digital delay compensation
                digital_lookahead_length = lookahead_samples_at_base_rate * TX_BB_SAMPLING_FACTOR \
                    - self.baseband_stage_delay_at_output_rate

                if digital_lookahead_length > lookahead_burst_length:
                    raise ValueError("Required digital lookahead exceeds physical duration of lookahead burst")

                # Store delay-compensated digital lookahead
                tx_burst_blocks[-1].lookahead_samples = \
                    (i_ch[:digital_lookahead_length], q_ch[:digital_lookahead_length])  # type: ignore

        if debug_return_stage == 'dsp':
            if repeatable:
                self.restore_state()
            else:
                self.previous_tx_burst = tx_burst_blocks[-1].get_metadata()
            return tx_burst_blocks

        # 7. Process analog segments
        for seg_index, analog_segment in enumerate(analog_segments):
            # 7a. concatenate the blocks samples data together
            start_index, end_index, prepend_flush, append_flush = analog_segment

            # Calculate the null time between this segment and the last burst
            null_subslots = 0
            if seg_index == 0:
                if self.previous_tx_burst is not None:
                    gap = tx_burst_blocks[start_index].start_time - self.previous_tx_burst.end_time
                    # We allow for retransmissions so this covers that case
                    if gap > 0:
                        null_subslots = gap
            else:
                null_end_index = analog_segments[seg_index-1][1]
                null_subslots = tx_burst_blocks[start_index].start_time - tx_burst_blocks[null_end_index].end_time

            segment_i_parts: list[NDArray[float64 | int64]] = []
            segment_q_parts: list[NDArray[float64 | int64]] = []
            samples_per_block: list[int] = []

            for index in range(start_index, end_index+1):
                burst_block = tx_burst_blocks[index]
                if not isinstance(burst_block.samples, tuple):
                    raise ValueError(f"Expected I,Q tuple data in `burst.samples` at index: {index}")

                i_ch, q_ch = burst_block.samples
                if i_ch.size != q_ch.size:
                    raise ValueError(f"Size of i_ch: {i_ch.size} doesn't match q_ch: {q_ch.size}; @ index: {index}")

                segment_i_parts.append(i_ch)
                segment_q_parts.append(q_ch)

                # store the length of the original data so we can extract later on
                samples_per_block.append(i_ch.size)

            # Attach lookahead when on the last segmetn
            segment_lookahead_length = 0
            if seg_index == len(analog_segments)-1:
                last_block = tx_burst_blocks[end_index]

                if last_block.lookahead_samples is not None:
                    if not isinstance(last_block.lookahead_samples, tuple):
                        raise ValueError(f"Expected I,Q tuple data in `burst.lookahead_samples` at index: {end_index}")
                    i_ch, q_ch = last_block.lookahead_samples
                    if i_ch.size != q_ch.size:
                        raise ValueError(f"Size of i_ch: {i_ch.size} doesn't match q_ch: {q_ch.size}; @" +
                                         f" {end_index} lookahead")

                    segment_i_parts.append(i_ch)
                    segment_q_parts.append(q_ch)
                    # Store original lookahead length value seperately for extraction later
                    segment_lookahead_length = i_ch.size

            segment_i = concatenate(segment_i_parts)
            segment_q = concatenate(segment_q_parts)

            # 7.b Convert digital samples to dac float representation
            dac_i, dac_q = self._dac_conversion(segment_i, segment_q, lookahead_length=segment_lookahead_length)

            # 7.c Analog reconstruction at full simulation rate
            analog_data = self._analog_reconstruction(dac_i, dac_q, prepend_flush, append_flush,
                                                      lookahead_length=segment_lookahead_length)
            committed_analog_length = sum(samples_per_block) * TRANSMIT_SIMULATION_SAMPLING_FACTOR
            analog_lookahead_length = analog_data.size - committed_analog_length

            if analog_data.size < committed_analog_length:
                raise ValueError(f"Analog reconstruction stage returned too little: expected {committed_analog_length}"
                                 f", got {analog_data.size}")

            # 7.d Apply upconversion/mixer non-linearities
            if not debug_return_stage == 'baseband':
                # Handle advancing state for null periods between segments
                if null_subslots > 0:
                    self._null_advance_mixer(null_subslots)
                # Process this segment
                analog_data = self._direct_upconversion_mixer(analog_data, lookahead_length=analog_lookahead_length)

                if analog_data.size != committed_analog_length + analog_lookahead_length:
                    raise ValueError(f"Mixer returned {analog_data.size} samples, expected: " +
                                     f"{committed_analog_length + analog_lookahead_length}")

            # 7.e Distribute the analog samples back into the blocks
            sample_offset = 0
            for block_offset, index in enumerate(range(start_index, end_index+1)):
                burst_block = tx_burst_blocks[index]
                output_samples = (samples_per_block[block_offset] * TRANSMIT_SIMULATION_SAMPLING_FACTOR)
                sample_end = sample_offset + output_samples
                if sample_end > analog_data.size:
                    raise ValueError(f"Expected block sample end index: {sample_end}, end index: {analog_data.size-1}")

                burst_block.samples = analog_data[sample_offset:sample_end]
                sample_offset = sample_end

            # Handle the lookahead extraction
            last_block = tx_burst_blocks[end_index]
            if analog_lookahead_length > 0:
                last_block.lookahead_samples = analog_data[sample_offset:]
            else:
                last_block.lookahead_samples = None

        if repeatable:
            self.restore_state()
        else:
            self.previous_tx_burst = tx_burst_blocks[-1].get_metadata()
        return tx_burst_blocks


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

    def save_state(self) -> None:
        super().save_state()

        self.mixer_phase_noise.save_state()
        self.realistic_dac.save_state()
        self.realistic_mixer.save_state()

    def restore_state(self) -> None:
        super().restore_state()

        self.mixer_phase_noise.restore_state()
        self.realistic_dac.restore_state()
        self.realistic_mixer.restore_state()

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
        self.baseband_stage_delay_at_output_rate = int(ceil(delay))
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

        # Calculate overall delay
        delay = self.baseband_stage_delay_at_output_rate * TRANSMIT_SIMULATION_SAMPLING_FACTOR
        delay += self.analog_reconstruction_delay_at_output_rate
        delay += self.mixer_stage_delay_output_rate
        self.total_delay_at_output_rate = delay

    def _null_advance_mixer(self, n_subslots: int):
        """
        base abstract method that advances a transmitter implementations mixer by `n_subslots` if it is present
        """
        n_samples = n_subslots * SUBSLOT_SAMPLE_LENGTH_SIM_RATE
        self.mixer_phase_noise.null_advance(n_samples)

    def _baseband_processing(self, symbol_complex_data: NDArray[complex64],
                             burst_ramp_periods: tuple[int, int],
                             prepend_flush: bool,
                             append_flush: bool,
                             lookahead_length: int | None = None,
                             repeatable: bool = False,
                             subslot_burst: bool = False) -> tuple[NDArray[int64], NDArray[int64]]:
        """
        Converts modulation bits into symbols, performs upsampling, ramping, and filtering using real Q1.17 data
        """
        lookahead_length = 0 if lookahead_length is None else lookahead_length

        if lookahead_length < 0 or lookahead_length >= symbol_complex_data.size:
            raise ValueError("Invalid lookahead length")

        if append_flush and lookahead_length != 0:
            raise ValueError("Cannot append flush when actual lookahead is provided")

        if subslot_burst:
            if not prepend_flush or not append_flush or lookahead_length:
                raise ValueError("Subslot bursts must be digitally isolated," +
                                 " expected prepend and append flushes to be true but found False")

        # 1. Determine if prepending and/or postpending zeros to flush is required
        start_offset = 0
        end_offset = 0
        # 1a. Prepend flush:
        if prepend_flush:
            insulated_input_data = concatenate((full(shape=BASE_SAMPLE_RATE_ZERO_FIR_FLUSH_COUNT,
                                               fill_value=complex64(1 + 0j), dtype=complex64),
                                               symbol_complex_data))
            start_offset = BASE_SAMPLE_RATE_ZERO_FIR_FLUSH_COUNT

        else:
            insulated_input_data = symbol_complex_data.copy()

        # 1b. Append Flush
        if append_flush:
            insulated_input_data = concatenate((insulated_input_data, full(shape=BASE_SAMPLE_RATE_ZERO_FIR_FLUSH_COUNT,
                                               fill_value=symbol_complex_data[-1], dtype=complex64)))
            end_offset = BASE_SAMPLE_RATE_ZERO_FIR_FLUSH_COUNT

        # 2. Upsample by x8 with zero insertions, and quantize data to Q1.17 fixed format stored in int64
        base_symbols = oversample_data_quantized(insulated_input_data, 1)

        valid_length = (insulated_input_data.size - lookahead_length - end_offset)
        avail_lookahead = (insulated_input_data.size - valid_length) * TX_BB_SAMPLING_FACTOR

        if avail_lookahead < self.baseband_stage_delay_at_output_rate:
            raise ValueError("Insufficient lookahead for group delay compensation")

        # 3. Perform RRC filtering
        i_ch, q_ch, valid_length = self.rrc_filter_stage.filter(base_symbols[0], base_symbols[1],
                                                                valid_length, 2, repeatable)
        # 4. Perform cleanup LPF'ing
        i_ch, q_ch, valid_length = self.clean_filter_stage.filter(i_ch, q_ch, valid_length, 0, repeatable)
        # 5. Perform x2 upsampling with zero insertions and filter - Part 1
        i_ch, q_ch, valid_length = self.halfband_1_stage.filter(i_ch, q_ch, valid_length, 1, repeatable)
        # 6. Perform x2 upsampling with zero insertions and filter - Part 2
        i_ch, q_ch, valid_length = self.halfband_2_stage.filter(i_ch, q_ch, valid_length, 1, repeatable)
        # 7. Perform x2 upsampling with zero insertions and filter - Part 3
        i_ch, q_ch, valid_length = self.halfband_3_stage.filter(i_ch, q_ch, valid_length, 1, repeatable)

        # 8. Extract useful part of burst
        usable_output_length = insulated_input_data.size * TX_BB_SAMPLING_FACTOR
        prepend_length = start_offset * TX_BB_SAMPLING_FACTOR
        pre_trim = prepend_length + self.baseband_stage_delay_at_output_rate

        valid_output_end = valid_length + self.baseband_stage_delay_at_output_rate

        if append_flush:
            # discard all remaining append flushing
            output_end = valid_output_end
        else:
            # retain remaining lookahead samples
            output_end = usable_output_length

        i_ch = i_ch[pre_trim:output_end].copy()
        q_ch = q_ch[pre_trim:output_end].copy()

        # 9. Perform ramping on signal
        i_ramped_symbols, q_ramped_symbols = power_ramping_quantized(i_ch.astype(int64), q_ch.astype(int64),
                                                                     burst_ramp_periods)

        # 10. Remove artificial half-symbol padding for subslot bursts
        if subslot_burst:
            i_ramped_symbols = i_ramped_symbols[:-HALF_BASEBAND_SAMPLING_FACTOR]
            q_ramped_symbols = q_ramped_symbols[:-HALF_BASEBAND_SAMPLING_FACTOR]

        return i_ramped_symbols, q_ramped_symbols

    def _dac_conversion(self, i_ch: NDArray[int64 | float64], q_ch: NDArray[int64 | float64],
                        lookahead_length: int | None = None) -> tuple[NDArray[float64], NDArray[float64]]:
        """
        Converts baseband processed data into float representation with realistic dac non-linearity
        """
        if lookahead_length is None:
            lookahead_length = 0
        if lookahead_length > i_ch.size or lookahead_length < 0:
            raise ValueError(f"Passed lookahead_length is: {lookahead_length}, which is out of expected range of"
                             f" [0, signal size: {i_ch.size}]")
        if i_ch.size != q_ch.size:
            raise ValueError(f"Expected i_ch: {i_ch.size} and q_ch: {q_ch.size} to match")
        # 1. Round Q17 data to 10bits for DAC
        if i_ch.dtype == int64 and q_ch.dtype == int64:
            i_float_data, q_float_data = self.realistic_dac.dac_conversion(i_ch.astype(int64), q_ch.astype(int64),
                                                                           valid_input_length=(i_ch.size
                                                                                               - lookahead_length))
        else:
            raise ValueError("Data type of i and or q channel is not int64")

        return i_float_data, q_float_data

    def _direct_upconversion_mixer(self, bb_signal: NDArray[complex128],
                                   lookahead_length: int | None = None) -> NDArray[complex128]:
        """
        Realistic direct conversion mixing, with I,Q channel offsets and gain errors and corrections, quadrature phase
        error and correction, finite carrier leakage, carrier frequency offset, and phase noise
        """
        if lookahead_length is None:
            lookahead_length = 0
        if lookahead_length > bb_signal.size or lookahead_length < 0:
            raise ValueError(f"Passed lookahead_length is: {lookahead_length}, which is out of expected range of"
                             f" [0, signal size: {bb_signal.size}]")
        rf_signal = self.realistic_mixer.upconvert(bb_signal, valid_input_length=bb_signal.size-lookahead_length)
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
        self.baseband_stage_delay_at_output_rate = int(ceil(delay))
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

        # Calculate overall delay
        delay = self.baseband_stage_delay_at_output_rate * TRANSMIT_SIMULATION_SAMPLING_FACTOR
        delay += self.analog_reconstruction_delay_at_output_rate
        delay += self.mixer_stage_delay_output_rate
        self.total_delay_at_output_rate = delay

    def _null_advance_mixer(self, n_subslots: int):
        """
        Method that advances a transmitter implementations mixer by `n_subslots` if it is present
        """
        pass

    def _baseband_processing(self, symbol_complex_data: NDArray[complex64],
                             burst_ramp_periods: tuple[int, int],
                             prepend_flush: bool,
                             append_flush: bool,
                             lookahead_length: int | None = None,
                             repeatable: bool = False,
                             subslot_burst: bool = False) -> tuple[NDArray[float64], NDArray[float64]]:
        """
        Converts modulation bits into symbols, performs upsampling, ramping, and filtering using ideal float data
        """
        lookahead_length = 0 if lookahead_length is None else lookahead_length

        if lookahead_length < 0 or lookahead_length >= symbol_complex_data.size:
            raise ValueError("Invalid lookahead length")

        if append_flush and lookahead_length != 0:
            raise ValueError("Cannot append flush when actual lookahead is provided")

        if subslot_burst:
            if not prepend_flush or not append_flush or lookahead_length:
                raise ValueError("Subslot bursts must be digitally isolated," +
                                 " expected prepend and append flushes to be true but found False")

        # 1. Determine if prepending and/or postpending zeros to flush is required
        start_offset = 0
        end_offset = 0
        # 1a. Prepend flush
        if prepend_flush:
            insulated_input_data = concatenate((full(shape=BASE_SAMPLE_RATE_ZERO_FIR_FLUSH_COUNT,
                                               fill_value=complex64(1 + 0j), dtype=complex64),
                                               symbol_complex_data))
            start_offset = BASE_SAMPLE_RATE_ZERO_FIR_FLUSH_COUNT

        else:
            insulated_input_data = symbol_complex_data.copy()

        # 1b. Append flush
        if append_flush:
            insulated_input_data = concatenate((insulated_input_data, full(shape=BASE_SAMPLE_RATE_ZERO_FIR_FLUSH_COUNT,
                                               fill_value=complex64(1 + 0j), dtype=complex64)))
            end_offset = BASE_SAMPLE_RATE_ZERO_FIR_FLUSH_COUNT

        # 2. Upsample by x8 with zero insertions format stored in float64
        base_symbols = oversample_data_float(insulated_input_data, 1)

        valid_length = (insulated_input_data.size - lookahead_length - end_offset)
        avail_lookahead = (insulated_input_data.size - valid_length) * TX_BB_SAMPLING_FACTOR

        if avail_lookahead < self.baseband_stage_delay_at_output_rate:
            raise ValueError("Insufficient lookahead for group delay compensation")

        # 3. Perform RRC filtering
        i_ch, q_ch, valid_length = self.rrc_filter_stage.filter(base_symbols[0], base_symbols[1],
                                                                valid_length, 2, repeatable)
        # 4. Perform cleanup LPF'ing
        i_ch, q_ch, valid_length = self.clean_filter_stage.filter(i_ch, q_ch, valid_length, 0, repeatable)
        # 5. Perform x2 upsampling with zero insertions and filter - Part 1
        i_ch, q_ch, valid_length = self.halfband_1_stage.filter(i_ch, q_ch, valid_length, 1, repeatable)
        # 6. Perform x2 upsampling with zero insertions and filter - Part 2
        i_ch, q_ch, valid_length = self.halfband_2_stage.filter(i_ch, q_ch, valid_length, 1, repeatable)
        # 7. Perform x2 upsampling with zero insertions and filter - Part 3
        i_ch, q_ch, valid_length = self.halfband_3_stage.filter(i_ch, q_ch, valid_length, 1, repeatable)

        # 8. Extract useful part of burst
        usable_output_length = insulated_input_data.size * TX_BB_SAMPLING_FACTOR
        prepend_length = start_offset * TX_BB_SAMPLING_FACTOR
        pre_trim = prepend_length + self.baseband_stage_delay_at_output_rate

        valid_output_end = valid_length + self.baseband_stage_delay_at_output_rate

        if append_flush:
            # discard all remaining append flushing
            output_end = valid_output_end
        else:
            # retain remaining lookahead samples
            output_end = usable_output_length

        i_ch = i_ch[pre_trim:output_end].copy()
        q_ch = q_ch[pre_trim:output_end].copy()

        # 9. Perform ramping on signal
        i_ramped_symbols, q_ramped_symbols = power_ramping_float(i_ch.astype(float64), q_ch.astype(float64),
                                                                 burst_ramp_periods)

        # 10. Remove artificial half-symbol padding for subslot bursts
        if subslot_burst:
            i_ramped_symbols = i_ramped_symbols[:-HALF_BASEBAND_SAMPLING_FACTOR]
            q_ramped_symbols = q_ramped_symbols[:-HALF_BASEBAND_SAMPLING_FACTOR]

        return i_ramped_symbols, q_ramped_symbols

    def _dac_conversion(self, i_ch: NDArray[int64 | float64], q_ch: NDArray[int64 | float64],
                        lookahead_length: int | None = None) -> tuple[NDArray[float64], NDArray[float64]]:
        """
        Converts baseband processed data into dac code representation, does not model DAC non linearities however.
        """
        if i_ch.size != q_ch.size:
            raise ValueError(f"Expected i_ch: {i_ch.size} and q_ch: {q_ch.size} to match")
        # 1. We have no errors in te ideal form
        i_float_data = i_ch.copy().astype(float64)
        q_float_data = q_ch.copy().astype(float64)

        return i_float_data, q_float_data

    def _direct_upconversion_mixer(self, bb_signal: NDArray[complex128],
                                   lookahead_length: int | None = None) -> NDArray[complex128]:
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
