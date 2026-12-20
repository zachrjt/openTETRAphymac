"""
transciever_devices.py contains class implementations of realistic blocks for a transiciever chain that include
error and correction (where possible based on hw design) elements.

Current it contains a:
1. RealisticTETRADAC implementation based off the AD9115
2. RealisticTETRAQuadratureMixer implementation based off the LTC5599

Current the primary requirement for realistic devices is that they have variable error/correction control during
initilization, i.e. you can selectively turn off specific impairments/errors

and that there exists a `.force_calibration()` method that will perform a calibration on the instance to set correction
terms as best as possible, the calibration method/implementation does not have to follow the exact end HW
implementation but should follow closely in method.
"""
from copy import deepcopy
from numpy import arange, array as np_array, complex128, cos, exp, float64, int64, mean, pi, polyfit, sin, sqrt, \
                  zeros, empty
from numpy.random import PCG64, Generator, SeedSequence
from numpy.typing import NDArray

from .impairments import PhaseNoiseSimulator
from .tx_rx_utilities import NUMBER_OF_FRACTIONAL_BITS, OPENTETRAPHYMAC_HW_DAC_BIT_NUMBER, q17_rounding
###################################################################################################


class RealisticTETRADAC:
    """
    RealisticTETRADAC is a class that implements the stage of conversion in a transmitter chain going from baseband data
    to an IF signal that has been filtered via a reconstruction filter and is a complex valued float signal.
    """
    DAC_BIT_DEPTH = OPENTETRAPHYMAC_HW_DAC_BIT_NUMBER
    BB_DSP_FRACTIONAL_BIT_WIDTH = NUMBER_OF_FRACTIONAL_BITS

    # I and Q channel offsets and gain errors
    # This
    apply_i_q_correction_state: bool
    apply_i_q_error_state: bool

    # I, Q crosstalk error
    apply_dac_non_linearities_state: bool

    _abs_inl: float
    _abs_dnl: float
    _i_sign_negative: bool
    _q_sign_negative: bool

    _db_ch_crosstalk: float

    _abs_ref_gain_error: float
    _abs_gain_match_error: float
    _abs_ch_offset_error: float

    _i_ch_seed: SeedSequence
    _q_ch_seed: SeedSequence
    _i_ch_generator: Generator
    _q_ch_generator: Generator

    i_ch_offset_correction: float
    q_ch_offset_correction: float
    i_ch_gain_correction: float
    q_ch_gain_correction: float

    i_ch_dac_inl_dnl_noise_buffer: None | NDArray[float64]
    q_ch_dac_inl_dnl_noise_buffer: None | NDArray[float64]

    _i_ch_dac_inl_dnl_noise_buffer_save: None | NDArray[float64]
    _q_ch_dac_inl_dnl_noise_buffer_save: None | NDArray[float64]

    def save_state(self):
        if self.i_ch_dac_inl_dnl_noise_buffer is not None and self.q_ch_dac_inl_dnl_noise_buffer is not None:
            self._i_ch_dac_inl_dnl_noise_buffer_save = self.i_ch_dac_inl_dnl_noise_buffer.copy()
            self._q_ch_dac_inl_dnl_noise_buffer_save = self.q_ch_dac_inl_dnl_noise_buffer.copy()
        else:
            self._i_ch_dac_inl_dnl_noise_buffer_save = None
            self._q_ch_dac_inl_dnl_noise_buffer_save = None
        self._i_ch_rng_state_save = deepcopy(self._i_ch_generator.bit_generator.state)
        self._q_ch_rng_state_save = deepcopy(self._q_ch_generator.bit_generator.state)

    def restore_state(self):
        if (self._i_ch_dac_inl_dnl_noise_buffer_save is not None and
           self._q_ch_dac_inl_dnl_noise_buffer_save is not None):
            self.i_ch_dac_inl_dnl_noise_buffer = self._i_ch_dac_inl_dnl_noise_buffer_save.copy()
            self.q_ch_dac_inl_dnl_noise_buffer = self._q_ch_dac_inl_dnl_noise_buffer_save.copy()
        else:
            self.i_ch_dac_inl_dnl_noise_buffer = None
            self.q_ch_dac_inl_dnl_noise_buffer = None
        self._i_ch_generator.bit_generator.state = deepcopy(self._i_ch_rng_state_save)
        self._q_ch_generator.bit_generator.state = deepcopy(self._q_ch_rng_state_save)

    def __init__(self, seed_seq: SeedSequence | None = None,
                 apply_i_q_error: bool = True,
                 apply_dac_non_linearities: bool = True):
        self._abs_inl = 0.1
        self._abs_dnl = 0.06

        self._abs_ref_gain_error = 0.02
        self._abs_gain_match_error = 0.01
        self._abs_ch_offset_error = 0.001

        self._db_ch_crosstalk = -95

        self.i_ch_offset_correction = 0.0
        self.q_ch_offset_correction = 0.0
        self.i_ch_gain_correction = 1.0
        self.q_ch_gain_correction = 1.0

        self.apply_i_q_correction_state = apply_i_q_error
        self.apply_i_q_error_state = self.apply_i_q_correction_state
        self.apply_dac_non_linearities_state = apply_dac_non_linearities

        # Handle the seed_seq and generators for the channels
        if seed_seq is None:
            seed_seq = SeedSequence()
        else:
            seed_seq = seed_seq
        self._i_ch_seed, self._q_ch_seed = seed_seq.spawn(2)

        self._i_ch_generator = Generator(PCG64(self._i_ch_seed))
        self._q_ch_generator = Generator(PCG64(self._q_ch_seed))
        self._i_ch_rng_state_save = deepcopy(self._i_ch_generator.bit_generator.state)
        self._q_ch_rng_state_save = deepcopy(self._q_ch_generator.bit_generator.state)

        # Calculate the init once random variables for errors and non-linearities
        self._i_sign_negative = self._i_ch_generator.random() < 0.5
        self._q_sign_negative = self._q_ch_generator.random() < 0.5

        self._i_ch_offset_err = self._i_ch_generator.uniform(-self._abs_ch_offset_error,
                                                             self._abs_ch_offset_error, 1)
        self._q_ch_offset_err = self._q_ch_generator.uniform(-self._abs_ch_offset_error,
                                                             self._abs_ch_offset_error, 1)
        # Generate gain offset errors
        if self._i_ch_generator.random() < 0.5:
            self._i_ch_gain_err = self._i_ch_generator.uniform(-self._abs_ref_gain_error,
                                                               self._abs_ref_gain_error, 1)
            self._q_ch_gain_err = self._i_ch_gain_err.copy()
            self._q_ch_gain_err += self._q_ch_generator.uniform(-self._abs_gain_match_error,
                                                                self._abs_gain_match_error, 1)
        else:
            self._q_ch_gain_err = self._q_ch_generator.uniform(-self._abs_ref_gain_error,
                                                               self._abs_ref_gain_error, 1)
            self._i_ch_gain_err = self._q_ch_gain_err.copy()
            self._i_ch_gain_err += self._i_ch_generator.uniform(-self._abs_gain_match_error,
                                                                self._abs_gain_match_error, 1)

        self.i_ch_dac_inl_dnl_noise_buffer = None
        self.q_ch_dac_inl_dnl_noise_buffer = None
        self._i_ch_dac_inl_dnl_noise_buffer_save = None
        self._q_ch_dac_inl_dnl_noise_buffer_save = None

    def _dac_conversion(self, i_ch: NDArray[int64],
                        q_ch: NDArray[int64],
                        valid_input_length: int | None = None,
                        correction: bool = True) -> tuple[NDArray[float64], NDArray[float64]]:
        """
        Converts baseband processed data in Q17 format to DAC codes and then to float values with realistic DAC
        non-linearities
        """
        if valid_input_length is None:
            valid_input_length = i_ch.size
        else:
            if valid_input_length > i_ch.size or valid_input_length < 0:
                raise ValueError("Expected `valid_input_length` to be at most the size of data or 0,"
                                 f" got: {valid_input_length} for data size: {i_ch.size}")
        if i_ch.size != q_ch.size:
            raise ValueError(f"Size of I ch. is: {i_ch.size}, expected same for Q ch. but got: {q_ch.size}")

        # 1. Convert Q17 data to 10bits for DAC
        i_dac_bits = q17_rounding(i_ch.astype(int64),
                                  "rti", self.BB_DSP_FRACTIONAL_BIT_WIDTH - (self.DAC_BIT_DEPTH-1))
        q_dac_bits = q17_rounding(q_ch.astype(int64),
                                  "rti", self.BB_DSP_FRACTIONAL_BIT_WIDTH - (self.DAC_BIT_DEPTH-1))

        # 2. Convert to float64 values
        i_float_data = i_dac_bits.astype(float64) / (1 << (self.DAC_BIT_DEPTH-1))
        q_float_data = q_dac_bits.astype(float64) / (1 << (self.DAC_BIT_DEPTH-1))

        # 3. Apply non-linearities
        # 3a. Apply the DAC gain and offset errors
        if self.apply_i_q_error_state:
            i_float_data *= (1 + self._i_ch_gain_err)
            q_float_data *= (1 + self._q_ch_gain_err)

            i_float_data += self._i_ch_offset_err
            q_float_data += self._q_ch_offset_err

        # 3.b Apply DNL/INL as a uniform random noise source as described in
        # 10.1109/IC3I.2014.7019821 Taheri S. M, and Mohammadi B.
        if self.apply_dac_non_linearities_state:
            sign = 1.0
            if self._i_sign_negative:
                sign = -1.0
            inl = sign * self._abs_inl
            dnl = sign * self._abs_dnl
            i_a = min(inl - dnl, inl + dnl) / 2**(OPENTETRAPHYMAC_HW_DAC_BIT_NUMBER - 1)
            i_b = max(inl - dnl, inl + dnl) / 2**(OPENTETRAPHYMAC_HW_DAC_BIT_NUMBER - 1)

            sign = 1.0
            if self._q_sign_negative:
                sign = -1.0
            inl = sign * self._abs_inl
            dnl = sign * self._abs_dnl
            q_a = min(inl - dnl, inl + dnl) / 2**(OPENTETRAPHYMAC_HW_DAC_BIT_NUMBER - 1)
            q_b = max(inl - dnl, inl + dnl) / 2**(OPENTETRAPHYMAC_HW_DAC_BIT_NUMBER - 1)

            #  Handle look ahead buffer
            n_samples = i_ch.size
            if self.i_ch_dac_inl_dnl_noise_buffer is None:
                buffer_len = 0
            else:
                buffer_len = self.i_ch_dac_inl_dnl_noise_buffer.size
            generate_len = max(0, n_samples - buffer_len)
            buffer_used = min(buffer_len, n_samples)

            # accounting variables for what samples from which array (old buffer or generate) must be saved
            old_remaining = max(0, buffer_len - valid_input_length)
            generate_consumed = max(0, valid_input_length - buffer_len)
            generate_remaining = generate_len - generate_consumed

            # Allocate the noise array
            i_ch_inl_dnl_noise = empty(shape=n_samples, dtype=float64)
            q_ch_inl_dnl_noise = empty(shape=n_samples, dtype=float64)

            # Prepend the buffer data as needed
            if buffer_used > 0 and (self.i_ch_dac_inl_dnl_noise_buffer is not None and
                                    self.q_ch_dac_inl_dnl_noise_buffer is not None):
                i_ch_inl_dnl_noise[:buffer_used] = self.i_ch_dac_inl_dnl_noise_buffer[:buffer_used]
                q_ch_inl_dnl_noise[:buffer_used] = self.q_ch_dac_inl_dnl_noise_buffer[:buffer_used]

            # Generate extra noise samples and postpend as needed
            y_i: NDArray[float64] | None = None
            y_q: NDArray[float64] | None = None
            if generate_len > 0:
                y_i = self._i_ch_generator.uniform(i_a, i_b, generate_len)
                y_q = self._q_ch_generator.uniform(q_a, q_b, generate_len)

                i_ch_inl_dnl_noise[buffer_used:] = y_i
                q_ch_inl_dnl_noise[buffer_used:] = y_q

            # Copy lookahead data samples into buffer or handle as needed if no lookahead
            buffer_size = old_remaining + generate_remaining
            if buffer_size > 0:
                new_i_buffer = empty(shape=buffer_size, dtype=float64)
                new_q_buffer = empty(shape=buffer_size, dtype=float64)
                # Copy any remaining buffer data
                if old_remaining and (self.i_ch_dac_inl_dnl_noise_buffer is not None and
                                      self.q_ch_dac_inl_dnl_noise_buffer is not None):
                    new_i_buffer[:old_remaining] = self.i_ch_dac_inl_dnl_noise_buffer[valid_input_length: buffer_len]
                    new_q_buffer[:old_remaining] = self.q_ch_dac_inl_dnl_noise_buffer[valid_input_length: buffer_len]
                # Add any new generated buffer data
                if generate_remaining > 0 and y_i is not None and y_q is not None:
                    new_i_buffer[old_remaining:] = y_i[generate_consumed:]
                    new_q_buffer[old_remaining:] = y_q[generate_consumed:]

                self.i_ch_dac_inl_dnl_noise_buffer = new_i_buffer
                self.q_ch_dac_inl_dnl_noise_buffer = new_q_buffer
            else:
                self.i_ch_dac_inl_dnl_noise_buffer = None
                self.q_ch_dac_inl_dnl_noise_buffer = None

            i_float_data += i_ch_inl_dnl_noise
            q_float_data += q_ch_inl_dnl_noise

            q_copy = q_float_data.copy() * (10 ** (self._db_ch_crosstalk/20))
            q_float_data += (i_float_data.copy() * (10 ** (self._db_ch_crosstalk/20)))
            i_float_data += q_copy

        # 4. Apply offset and gain correction
        if self.apply_i_q_correction_state and correction:
            i_float_data += self.i_ch_offset_correction
            i_float_data *= self.i_ch_gain_correction

            q_float_data += self.q_ch_offset_correction
            q_float_data *= self.q_ch_gain_correction

        return i_float_data, q_float_data

    def dac_conversion(self, i_ch: NDArray[int64], q_ch: NDArray[int64], valid_input_length: int | None = None,
                       correction: bool = True, repeatable: bool = False) -> tuple[NDArray[float64], NDArray[float64]]:
        """
        Converts baseband processed data in Q17 format to DAC codes and then to float values with realistic DAC
        non-linearities
        """
        if repeatable:
            self.save_state()

        i_float_data, q_float_data = self._dac_conversion(i_ch, q_ch, valid_input_length, correction)

        if repeatable:
            self.restore_state()

        return i_float_data, q_float_data

    def force_calibration(self) -> None:
        # +/- 0.75, +/- 0.5, +/- 0.25, 0 FS for Q17 data to test
        test_points = np_array([-(3 << 15), -(2 << 15), -(1 << 15), 0, (1 << 15), (2 << 15), (3 << 15)], dtype=int64)
        expected_points = float64(test_points) / (1 << 17)
        n_points = 6400  # 10 symbols worth of test points at a cal value
        i_averaged_points = zeros(shape=test_points.size, dtype=float64)
        q_averaged_points = zeros(shape=test_points.size, dtype=float64)
        for i, x in enumerate([i_averaged_points, q_averaged_points]):
            for j, level in enumerate(test_points):
                if i == 0:
                    i_ch = np_array([level for _ in range(n_points)], dtype=int64)
                    q_ch = zeros(shape=i_ch.size, dtype=int64)
                else:
                    q_ch = np_array([level for _ in range(n_points)], dtype=int64)
                    i_ch = zeros(shape=q_ch.size, dtype=int64)

                i_out, q_out = self.dac_conversion(i_ch, q_ch, correction=False)
                if i == 0:
                    x[j] = mean(i_out)
                else:
                    x[j] = mean(q_out)

        # I calibration
        i_m, i_b = polyfit(expected_points, i_averaged_points, 1)
        self.i_ch_gain_correction = 1.0 / i_m
        self.i_ch_offset_correction = -i_b

        q_m, q_b = polyfit(expected_points, q_averaged_points, 1)
        self.q_ch_gain_correction = 1.0 / q_m
        self.q_ch_offset_correction = -q_b

###################################################################################################


class RealisticTETRAQuadratureMixer:
    """
    RealisticTETRAQuadratureMixer is a class that implements the stage of conversion in a transmitter chain going
    from a IF baseband signal that to an RF signal (centered at baseband for simulation purposes),
    it applies channel offset and gain errors and correction, phase correction, carrier leakage, carrier frequency
    offset, and phase noise
    """
    f_sim: int

    # I and Q channel offsets and gain errors
    apply_i_q_correction_state: bool
    apply_i_q_error_state: bool
    _channel_gain_error_db: float
    _channel_gain_correction: float
    _i_ch_offset_error: float
    _q_ch_offset_error: float
    _i_ch_offset_correction: float
    _q_ch_offset_correction: float
    _i_q_error_seed: SeedSequence
    _i_q_error_generator: Generator

    # Quadrature error
    apply_quadrature_error_state: bool
    apply_quadrature_correction_state: bool
    _quadrature_phase_error: float
    _quadrature_phase_correction: float
    _quadrature_seed: SeedSequence
    _quadrature_generator: Generator

    # Carrier leakage
    apply_carrier_leakage_state: bool
    _carrier_leakage_magnitude: float
    _carrier_leakage_phase: float
    _carrier_seed: SeedSequence
    _carrier_generator: Generator

    # Carrier frequency offset
    apply_cfo_error_state: bool
    carrier_frequency_offset_hz: float
    cfo_phase: float
    cfo_phase_save: float

    # Phase Noise
    apply_phase_noise_state: bool
    mixer_phase_noise: PhaseNoiseSimulator

    # Gain and lo
    lo_frequency: float
    signal_gain: float

    def save_state(self):
        self.cfo_phase_save = self.cfo_phase

    def restore_state(self):
        self.cfo_phase = self.cfo_phase_save

    def __init__(self, f_sim: int, phase_noise_mask: dict[str, tuple[float, float]],
                 gain_db: float,
                 seed_seq: SeedSequence | None = None, *,
                 apply_i_q_error: bool = True,
                 apply_quadrature_error: bool = True,
                 apply_carrier_leakage: bool = True,
                 apply_cfo_error: bool = True,
                 apply_phase_noise: bool = True):
        self.f_sim = f_sim
        if seed_seq is None:
            seed_seq = SeedSequence()
        else:
            seed_seq = seed_seq
        self._carrier_seed, self._quadrature_seed, self._i_q_error_seed, self._phase_noise_seed = seed_seq.spawn(4)

        self.signal_gain = 10 ** (gain_db/20)  # Gain is set to 1.0 for now

        # Phase noise
        self.apply_phase_noise_state = apply_phase_noise
        self.mixer_phase_noise = PhaseNoiseSimulator(f_sim, phase_noise_mask, self._phase_noise_seed)

        # Carrier frequency offset
        self.apply_cfo_error_state = apply_cfo_error
        self._carrier_generator = Generator(PCG64(self._carrier_seed))
        self.carrier_frequency_offset_hz = self._carrier_generator.uniform(-100, 100)
        self.cfo_phase = self._carrier_generator.uniform(-1, 1) * pi
        self.cfo_phase_save = self.cfo_phase

        # Carrier leakage error variable config
        self.apply_carrier_leakage_state = apply_carrier_leakage
        self._carrier_leakage_phase = self._carrier_generator.uniform(-1, 1) * pi
        # Carrier leakage is -58.6dBm taken from LTC5599 datasheet 900MHz LO section
        self._carrier_leakage_magnitude = sqrt(50 * (10**(-58.6/10))/1000)

        # Quadrature Error variable config
        self.apply_quadrature_error_state = apply_quadrature_error
        self.apply_quadrature_correction_state = self.apply_quadrature_error_state
        self._quadrature_generator = Generator(PCG64(self._quadrature_seed))
        # Quadrature error is estimated by taking the -1.2deg value for LTC5598 at 1600MHz (AN146), then assuming some
        # process variation around that value with 1/8 of the magnitude
        self._quadrature_phase_error = (-1.2 + self._quadrature_generator.uniform(-1.2/8, 1.2/8)) * (pi / 180)
        self._quadrature_phase_correction = 0.0

        # I, Q offset, gain error variable config
        self.apply_i_q_error_state = apply_i_q_error
        self.apply_i_q_correction_state = self.apply_i_q_error_state
        self._i_q_error_generator = Generator(PCG64(self._i_q_error_seed))

        # Gain error
        # Gain term of 0.05 dB is assumed to be abs gain error (i.e. could be +/-) taken from LTC5598 at 1600 MHz AN146
        # then assuming a process variation of +/-0.02 dB around that
        self._channel_gain_error_db = (0.05 + self._i_q_error_generator.uniform(-0.02, 0.02))
        self._channel_gain_error_db *= (-1 if self._i_q_error_generator.random() < 0.5 else 1)
        self._channel_gain_correction = 1.0

        # For the modulator a basic +/-1mV error offset is assumed here
        self._i_ch_offset_error = self._i_q_error_generator.uniform(-0.001, 0.001)
        self._q_ch_offset_error = self._i_q_error_generator.uniform(-0.001, 0.001)
        self._i_ch_offset_correction = 0.0
        self._q_ch_offset_correction = 0.0

    def upconvert(self, bb_signal: NDArray[complex128],
                  valid_input_length: int | None = None,
                  correction: bool = True):
        if valid_input_length is None:
            valid_input_length = bb_signal.size

        if valid_input_length > bb_signal.size:
            raise ValueError(f"Passed valid input length is {valid_input_length}, which is greater than signal size"
                             f" passed: {bb_signal.size}")
        if valid_input_length <= 0:
            raise ValueError(f"Passed valid input length is {valid_input_length}, which is not > 0")
        if_signal = bb_signal.copy()
        i_ch = if_signal.real
        q_ch = if_signal.imag

        # 1. Apply channel offset and gain errors and correction
        i_ch_offset_term = 0.0
        i_ch_gain_term = self.signal_gain
        q_ch_offset_term = 0.0
        q_ch_gain_term = self.signal_gain
        if self.apply_i_q_error_state:
            i_ch_offset_term += self._i_ch_offset_error
            q_ch_offset_term += self._q_ch_offset_error
            # We apply the gain error as a relative symmetric imbalance
            i_ch_gain_term *= 10 ** (-self._channel_gain_error_db / 40)
            q_ch_gain_term *= 10 ** (+self._channel_gain_error_db / 40)

        if self.apply_i_q_correction_state and correction:
            i_ch_offset_term += self._i_ch_offset_correction
            q_ch_offset_term += self._q_ch_offset_correction
            q_ch_gain_term *= self._channel_gain_correction

        if self.apply_i_q_correction_state or self.apply_i_q_error_state:
            i_ch += i_ch_offset_term
            i_ch *= i_ch_gain_term
            q_ch += q_ch_offset_term
            q_ch *= q_ch_gain_term
        else:
            i_ch *= i_ch_gain_term
            q_ch *= q_ch_gain_term

        # 2. Apply quadrature phase error and correction
        phase_term = 0.0
        if self.apply_quadrature_error_state:
            phase_term = self._quadrature_phase_error
        if self.apply_quadrature_correction_state and correction:
            phase_term += self._quadrature_phase_correction
        if self.apply_quadrature_correction_state or self.apply_quadrature_error_state:
            i_ch -= q_ch * sin(phase_term)
            q_ch *= cos(phase_term)

        # 3. Apply carrier leakage
        if self.apply_carrier_leakage_state:
            if_signal += (self._carrier_leakage_magnitude*exp(1j*self._carrier_leakage_phase))

        # 4. Apply CFO
        if self.apply_cfo_error_state:
            delta_phi = 2 * pi * (self.carrier_frequency_offset_hz / self.f_sim)
            phase_values = self.cfo_phase + (delta_phi * arange(if_signal.size, dtype=float64))
            if_signal *= exp(1j*phase_values)
            self.cfo_phase = (self.cfo_phase + (delta_phi * valid_input_length)) % (2 * pi)

        # 5. Apply phase noise
        if self.apply_phase_noise_state:
            rf_signal = self.mixer_phase_noise.apply_phase_noise(if_signal, valid_input_length)
        else:
            rf_signal = if_signal

        return rf_signal

    def force_calibration(self) -> None:
        pass


class RealisticTETRAblockAmplifier:
    """
    RealisticTETRAblockAmplifier is class that implements a gain stage with its non-idealities.
    """
    def __init__(self) -> None:
        raise NotImplementedError
