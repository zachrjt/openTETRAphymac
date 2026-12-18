"""
physical_channels.py contains the implementations for each type of valid uplink and downlink burst for TETRA V1.0 2.4.2.
each burst has in-depth validation methods to ensure only permissible bursts are being constructed based on subslot,
slot, frame, multiframe numbers and physical channels.

Each burst contains a construct_burst_sequence method which takes in 1-3 logical channels, depedant on the type of burst
, validates that the input logical channels are valid and a burst can be built with the passed Physical Channel object
during initilization and the current `TDMATime` in terms of timeslot, frame, multiframe

It then constructs the 510 modulation bits for the burst using the logical channel data and training sequences,
phase adjustment bits, etc.

"""
from typing import ClassVar, Protocol, Self, overload
from dataclasses import dataclass, field
from functools import total_ordering

from numpy import uint8, array, empty, zeros
from numpy.typing import NDArray

from .constants import CONTROL_FRAME_NUMBER, HYPERFRAME_MULTIFRAME_LENGTH, MULTIFRAME_TDMAFRAME_LENGTH, \
    TDMAFRAME_TIMESLOT_LENGTH, TIMESLOT_BIT_LENGTH, TIMESLOT_SUBSLOT_LENGTH, PhysicalChannelType, LinkDirection, \
    BurstContent, ChannelKind, ChannelName, OPENTETRAPHYMAC_DEFAULT_UL_FREQUENCY, \
    OPENTETRAPHYMAC_DEFAULT_DL_FREQUENCY, BurstContinuity, VDBurstTypes
from .logical_channels import BLCH, BNCH, BSCH, CLCH, SCH_HD, SCH_F, SCH_HU, AACH, LogicalChannelVD, \
    TrafficChannel, STCH
from .modulation import calculate_phase_adjustment_bits

# Per EN 300 392-2 V2.4.2 - 9.4.4.3.1
FREQUENCY_CORRECTION_FIELD = array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                    1, 1, 1, 1, 1, 1, 1, 1], dtype=uint8)

# Per EN 300 392-2 V2.4.2 - 9.4.4.3.2
NORMAL_TRAINING_SEQUENCE = array([[1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0],
                                  [0, 1, 1, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0],
                                  [1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1]], dtype=uint8)

# Per EN 300 392-2 V2.4.2 - 9.4.4.3.3
EXTENDED_TRAINING_SEQUENCE = array(
    [1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1], dtype=uint8)

# Per EN 300 392-2 V2.4.2 - 9.4.4.3.4
SYNCHRONIZATION_TRAINING_SEQUENCE = array(
    [1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0,
     0, 0, 0, 1, 1, 0, 0, 1, 1, 1], dtype=uint8)

# Per EN 300 392-2 V2.4.2 - 9.4.4.3.5
TAIL_BITS = array([1, 1, 0, 0], dtype=uint8)

# Per EN 300 392-2 V2.4.2 - 9.4.4.3.6
PHASE_ADJUSTMENT_SYMBOL_RANGE = {"a": (7, 121), "b": (122, 248), "c": (7, 107), "d": (108, 248), "e": (111, 229),
                                 "f": (0, 110), "g": (2, 116), "h": (117, 243), "i": (2, 102), "j": (103, 243)}


###################################################################################################
@dataclass(slots=True)
@total_ordering
class TDMATime:
    '''
    `TDMATime` is a time implementation for openTETRAphymac that makes keeping track of time easier for display and
    record keeping purposes. `TDMATime` is based around the time structure that TETRA 1.0 uses which is as follows:

    1. **Hyperframe**: Contains 60 multiframes, = 61.2 s
    2. **Multiframe**: Contains 18 TDMA frames, = 1.02 s
    3. **(TDMA) Frame**: Contains 4 timeslots, = 56.67 ms
    4. **Timeslot**: Contains 2 subslots, = 14.167 ms
    5. **Subslot**: The smallest duration of a possible TETRA burst, 7.08ms

    A TDMATime object is a discrete time, it does not have the ability to specify a duration, for bursts, a duration
    is specified typically by a `start_time` and an `end_time` which may be a property instead equal to `start_time` +
    `subslot_width`

    Internally TDMATime uses an `absolute_counter` that increments based on subslots, it also include logical and
    plus-minus operations dunder (double-under score) overiding, allow for easy use of TDMATime objects for comparision
    and sorting as well as calculations.
    '''
    absolute_counter: int = 1

    def __init__(self, hyperframe: int = 1, multiframe: int = 1,
                 frame: int = 1, timeslot: int = 1, subslot: int = 1, *,
                 absolute_counter: int | None = None):
        """
        Initilizes a `TDMATime` object either by specifying an `absolute_counter` from another TDMATime object,
        or by manually specifying the Hyperframe, multiframe, frame, timeslot, and subslot numbers.

        NOTE: Do not specify both `absolute_counter` and the various other TDMA counters, either or.

        :param hyperframe: Hyperframe number of resulting TDMATime object
        :type hyperframe: int, range: >= 1, default 1
        :param multiframe: Multiframe number of resulting TDMATime object
        :type multiframe: int, range: [1, 60], default 1
        :param frame: Frame number of resulting TDMATime object
        :type frame: int, range: [1, 18], default 1
        :param timeslot: Timeslot number of resulting TDMATime object
        :type timeslot: int, range: [1, 4], default 1
        :param subslot: Subslot number of resulting TDMATime object
        :type subslot: int, range: [1, 2], default 1
        :param absolute_counter: `absolute_counter` value of resulting TDMATime object, **NOTE:** caller should either
         specify values for the TDMA counters and leave `absolute_counter` as None, or specify `absolute_counter` and
         leave counters as default/unspecified, can use another TDMATime object's `absolute_counter` for ease of init
        :type absolute_counter: int | None, int range >= 0, default None
        :return: TDMATime object initialized to the time value specified.
        :rtype: TDMATime
        """
        if absolute_counter is not None and (hyperframe != 1 or
                                             multiframe != 1 or
                                             frame != 1 or
                                             timeslot != 1 or
                                             subslot != 1):
            raise ValueError("Specify either absolute_counter or TDMA counter values not both")

        if absolute_counter is not None:
            self.absolute_counter = absolute_counter
        else:
            self.absolute_counter = self._derive_absolute_counter(hyperframe, multiframe, frame,
                                                                  timeslot, subslot)

    @staticmethod
    def _derive_absolute_counter(hn: int, mn: int, fn: int, tn: int, ssn: int) -> int:
        """
        Static method used to derive the `absolute_counter` value from the various TDMA counter int values

        :return: `absolute_counter` value for use in a `TDMATime` object
        :rtype: int
        """
        hn = max(hn, 1)
        mn = mn if mn in range(1, HYPERFRAME_MULTIFRAME_LENGTH+1) else 1
        fn = fn if fn in range(1, MULTIFRAME_TDMAFRAME_LENGTH+1) else 1
        tn = tn if tn in range(1, TDMAFRAME_TIMESLOT_LENGTH+1) else 1
        ssn = ssn if ssn in range(1, TIMESLOT_SUBSLOT_LENGTH+1) else 1

        cn = (hn - 1) * (HYPERFRAME_MULTIFRAME_LENGTH * MULTIFRAME_TDMAFRAME_LENGTH *
                         TDMAFRAME_TIMESLOT_LENGTH * TIMESLOT_SUBSLOT_LENGTH)
        cn += (mn - 1) * (MULTIFRAME_TDMAFRAME_LENGTH * TDMAFRAME_TIMESLOT_LENGTH *
                          TIMESLOT_SUBSLOT_LENGTH)
        cn += (fn - 1) * (TDMAFRAME_TIMESLOT_LENGTH * TIMESLOT_SUBSLOT_LENGTH)
        cn += (tn - 1) * TIMESLOT_SUBSLOT_LENGTH
        cn += (ssn - 1)
        return cn

    @property
    def hyperframe(self) -> int:
        """
        Calculates and returns the value of the hyperframe for a TDMATime object based on the internal
        `absolute_counter` value.
        """
        return self.absolute_counter // (HYPERFRAME_MULTIFRAME_LENGTH *
                                         MULTIFRAME_TDMAFRAME_LENGTH *
                                         TDMAFRAME_TIMESLOT_LENGTH *
                                         TIMESLOT_SUBSLOT_LENGTH) + 1

    @property
    def multiframe(self) -> int:
        """
        Calculates and returns the value of the multiframe for a TDMATime object based on the internal
        `absolute_counter` value.
        """
        return self.absolute_counter // (MULTIFRAME_TDMAFRAME_LENGTH *
                                         TDMAFRAME_TIMESLOT_LENGTH *
                                         TIMESLOT_SUBSLOT_LENGTH) % HYPERFRAME_MULTIFRAME_LENGTH + 1

    @property
    def frame(self) -> int:
        """
        Calculates and returns the value of the frame for a TDMATime object based on the internal
        `absolute_counter` value.
        """
        return self.absolute_counter // (TDMAFRAME_TIMESLOT_LENGTH *
                                         TIMESLOT_SUBSLOT_LENGTH) % MULTIFRAME_TDMAFRAME_LENGTH + 1

    @property
    def timeslot(self) -> int:
        """
        Calculates and returns the value of the timeslot for a TDMATime object based on the internal
        `absolute_counter` value.
        """
        return self.absolute_counter // (TIMESLOT_SUBSLOT_LENGTH) % TDMAFRAME_TIMESLOT_LENGTH + 1

    @property
    def subslot(self) -> int:
        """
        Calculates and returns the value of the subslot for a TDMATime object based on the internal
        `absolute_counter` value.
        """
        return self.absolute_counter % TIMESLOT_SUBSLOT_LENGTH + 1

    def advance_subslots(self, subslots: int = 1):
        """
        Advances the TDMATime object by `subslots` number of subslots
        """
        self.absolute_counter += subslots

    def advance_to_next_timeslot(self):
        """
        Advances the TDMATime object to the next timeslot
        """
        self.absolute_counter += TIMESLOT_SUBSLOT_LENGTH - (self.absolute_counter % TIMESLOT_SUBSLOT_LENGTH)

    def is_same_hyperframe(self, other: Self) -> bool:
        """
        Returns True if current TDMATime object and `other` one are within the same hyperframe, else False
        """
        return other.hyperframe == self.hyperframe

    def is_same_multiframe(self, other: Self) -> bool:
        """
        Returns True if current TDMATime object and `other` one are within the same multiframe, else False
        """
        return other.multiframe == self.multiframe and self.is_same_hyperframe(other)

    def is_same_frame(self, other: Self) -> bool:
        """
        Returns True if current TDMATime object and `other` one are within the same frame, else False
        """
        return other.frame == self.frame and self.is_same_multiframe(other)

    def is_same_timeslot(self, other: Self) -> bool:
        """
        Returns True if current TDMATime object and `other` one are within the same timeslot, else False
        """
        return self.timeslot == other.timeslot and self.is_same_frame(other)

    def is_adjacent_timeslot(self, other: Self) -> bool:
        """
        Returns True if current TDMATime object and `other` one are adjacent/bordering timeslots, else False
        """
        return abs(other.timeslot - self.timeslot) == 1

    def copy(self) -> Self:
        return type(self)(absolute_counter=self.absolute_counter)

    def __add__(self, other: object) -> Self:
        if not isinstance(other, int):
            return NotImplemented

        t = self.copy()
        t.absolute_counter += other
        return t

    @overload
    def __sub__(self, other: "TDMATime") -> int: ...

    @overload
    def __sub__(self, other: int) -> Self: ...

    def __sub__(self, other: object) -> int | Self:
        if isinstance(other, TDMATime):
            return self.absolute_counter - other.absolute_counter

        if isinstance(other, int):
            t = self.copy()
            t.absolute_counter -= other
            return t

        return NotImplemented

    def __iadd__(self, other: object) -> Self:
        if not isinstance(other, int):
            return NotImplemented

        self.absolute_counter += other
        return self

    def __radd__(self, other: object) -> Self:
        return self.__add__(other)

    def __isub__(self, other: object) -> Self:  # type: ignore[misc]
        if not isinstance(other, int):
            return NotImplemented

        self.absolute_counter -= other
        return self

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TDMATime):
            return NotImplemented
        return self.absolute_counter == other.absolute_counter

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, TDMATime):
            return NotImplemented
        return self.absolute_counter < other.absolute_counter

    def __repr__(self) -> str:
        r_str = f"HN-MN-FN:TN.SSN : {self.hyperframe:03d}-{self.multiframe:02d}"
        r_str += f"-{self.frame:02d}:{self.timeslot:01d}.{self.subslot:01d}"
        return r_str


@dataclass(frozen=True, slots=True, order=True)
class RFCarrier:
    '''
    `RFCarrier` is a physical channel atribute class that keeps track of transmitted RF channels. In TETRA V1.0,
    a RF channel is a pair of unique Uplink and Downlink frequencies, with a some duplex spacing, usally in terms of
    10's of MHz. With channel spacing compared to other RFCarriers in integers of 25 KHz channel spacing.

    `RFCarrier` has the following values:

    - `channel_number`: An unique int that is assigned to every RF Channel (pair of uplink and downlink frequencies)
    - `main_carrier`: A bool that designates wether a RFCarrier is a main carrier for a BS
        - A main carrier is the RF carrier in which a BS uses as the fundamental general access control carrier
         and is designated MCCH (Main Control CHannel) and allows for unique, more frequent control signalling on it
    - `ul_frequency`: A unique float value that designates the uplink (MS->BS) frequency of the RF channel
    - `dl_frequency`: A unique float value that designates the downlink (BS->MS) frequency of the RF channel
    '''
    channel_number: int  # The channel number
    main_carrier: bool = field(compare=False)  # If the carrier used is considered the "mainCarrier"

    ul_frequency: float = field(compare=False)  # The UL frequency for MS->BS tx
    dl_frequency: float = field(compare=False)  # The DL frequency for BS->MS tx

    @property
    def id(self) -> int:
        """
        Currently returns the `channel_number` int value used to lookup RFCarriers
        """
        return self.channel_number

    def __repr__(self) -> str:
        r_str = f"RF Carrier: {self.channel_number},"
        r_str += f" main carrier?={self.main_carrier}"
        r_str += f"UL Freq.: {self.ul_frequency/1E6:.3f} MHz, DL Freq.: {self.dl_frequency/1E6:.3f}"
        return r_str


@dataclass(slots=True)
class PhysicalChannel:
    '''
    `PhysicalChannel` is a modified implementation of a Physical Channel that TETRA V1.0 defines, which is an RF carrier
    , channel type, and a timeslot.

    Unlike the TETRA standard definition, a single timeslot is not specified in an `PhysicalChannel`
    , instead a tuple of allowed timeslots is used, while an actual burst timeslots in the form of `TDMATime`
    objects are used in parallel to keep timekeeping centralized in one dataclass.

    **Note**:
    - For use within the TETRA standard, a PhysicalChannel refers to a 1 RFCarrier + timeslot + channel type.
    - In operation however, multi subsequent timeslots can be allocated if the MS supported it,
     see multi-slot transmission in stnd., to simplify this and prevent keeping track of numerous channels,
     openTETRAphymac simplifies this down to a `PhysicalChannel` object being able to represent:
        - 1 RFCarrier, 1 channel type (traffic, control, unassigned), and up to 4 permitted timeslots
    - This greatly reduces the number of channels to keep track of, now the user and MAC scheduler implementations
     can focus more on keeping track of RF carriers, the physical channel type, and the scheduling rules and less
     on duplicating `PhysicalChannel` instances

    `PhysicalChannel` has the following values:

    - `channel_type`: The type of physical channel, either `TRAFFIC_CHANNEL`, `CONTROL_CHANNEL`, or `UNASGN_CHANNEL`
    - `carrier`: An `RFCarrier` object that defines the RF parameters of the physical channel
    - `allowed_timeslots`: A tuple of int timeslot values that the `PhysicalChannel` object is permitted to be assigned
     on for the specified `channel_type`

    '''
    channel_type: PhysicalChannelType  # The type of physical channel (CP,TP,UP)
    carrier: RFCarrier
    allowed_timeslots: tuple[int, ...]

    def __init__(self, channel_type: PhysicalChannelType,
                 channel_number: int = 1, main_carrier: bool = False,
                 ul_frequency: float = OPENTETRAPHYMAC_DEFAULT_UL_FREQUENCY,
                 dl_frequency: float = OPENTETRAPHYMAC_DEFAULT_DL_FREQUENCY,
                 carrier: RFCarrier | None = None,
                 allowed_timeslots: tuple[int, ...] = (1, 2, 3, 4)):
        """
        Initilizes a `PhysicalChannel` object, specify the `channel_typ` and `allowed_timeslots` for the channel
        and then either pass a premade `RFCarrier` object via `carrier` or specify the construction of one.
        Refer to the note below for more details on `RFCarrier` specification

        **NOTE:** Either pass a premade `RFCarrier` object via `carrier` or specifiy
        `channel_number`, `main_carrier`, `ul_frequency` and `dl_frequency` to construct one internally.

        :param channel_type: The TETRA channel type, either traffic, control, or unassigned.
        :type channel_type: `PhysicalChannelType`, PhysicalChannelType.TRAFFIC_CHANNEL,
         PhysicalChannelType.UNASGN_CHANNEL, PhysicalChannelType.CONTROL_CHANNEL
        :param channel_number: The channel number of the `RFCarrier` that will be constructed internally
        :type channel_number: int, default = 1
        :param ul_frequency: The uplink (MS->BS) frequency of the `RFCarrier` that will be constructed internally
        :type ul_frequency: float, default = `OPENTETRAPHYMAC_DEFAULT_TX_FREQUENCY`
        :param dl_frequency: The downlink (BS->MS) frequency of the `RFCarrier` that will be constructed internally
        :type dl_frequency: float, default = `OPENTETRAPHYMAC_DEFAULT_RX_FREQUENCY`
        :param carrier: A premade `RFCarrier` object to be used in place of specifing the `RFCarrier` parameters,
         refer to note above for more info.
        :type carrier: `RFCarrier` | None, default is None
        """
        self.channel_type = channel_type
        if carrier is None:
            self.carrier = RFCarrier(channel_number, main_carrier, ul_frequency, dl_frequency)
        else:
            self.carrier = carrier
        self.allowed_timeslots = allowed_timeslots

    def __repr__(self) -> str:
        r_str = f"Physical Channel: {self.carrier.channel_number}, type: {self.channel_type.value},"
        r_str += f" main carrier?={self.carrier.main_carrier}"
        r_str += f"UL Freq.: {self.carrier.ul_frequency/1E6:.3f} MHz, DL Freq.: {self.carrier.dl_frequency/1E6:.3f}"
        r_str += f", Allowed timeslots: {self.allowed_timeslots}"
        return r_str

    def add_allowed_timeslot(self, timeslot: int) -> None:
        """
        Adds a `timeslot` int to the `allowed_timeslots` tuple for which the `PhysicalChannel` object is permitted to
        transmit on, if already present does nothing.

        :param timeslot: timeslot value for which to add the `allowed_timeslots` tuple
        :type time_slot: int, range: [1, `TDMAFRAME_TIMESLOT_LENGTH`]
        """
        if timeslot not in self.allowed_timeslots:
            if 1 <= timeslot <= TDMAFRAME_TIMESLOT_LENGTH:
                self.allowed_timeslots = self.allowed_timeslots + (timeslot,)
            else:
                raise ValueError(f"The passed timeslot to be allowed for `PhysicalChannel` is: {timeslot}"
                                 f", expected value in range: [1,{TDMAFRAME_TIMESLOT_LENGTH}]")

    def remove_allowed_timeslot(self, timeslot: int) -> None:
        """
        Removes a `timeslot` int from the `allowed_timeslots` tuple for which the `PhysicalChannel` object is permitted
        to transmit on, if the `timeslot` is not present, does nothing.

        :param timeslot: timeslot value for which to remove from the `allowed_timeslots` tuple
        :type time_slot: int, range: [1, `TDMAFRAME_TIMESLOT_LENGTH`]
        """
        if timeslot in self.allowed_timeslots:
            if 1 <= timeslot <= TDMAFRAME_TIMESLOT_LENGTH:
                temp = list(self.allowed_timeslots)
                temp.remove(timeslot)
                self.allowed_timeslots = tuple(temp)
            else:
                raise ValueError(f"The passed timeslot to be allowed for `PhysicalChannel` is: {timeslot}"
                                 f", expected value in range: [1,{TDMAFRAME_TIMESLOT_LENGTH}]")

###################################################################################################


@dataclass(slots=True, init=False, eq=False)
class Burst():
    # class constants
    sn_max: ClassVar[int]  # Max number of modulation bits in burst
    start_guard_bit_period: ClassVar[int]  # The initial guard period / delay in bits (default)
    end_guard_bit_period: ClassVar[int]  # The end guard period in bits (default)
    subslot_width: ClassVar[int]  # How many subslots does the burst take up: 1 or 2

    ALLOWED_PHY: ClassVar[set[PhysicalChannelType]]  # Permissible physical channel types for the burst class
    DEFAULT_PHY: ClassVar[PhysicalChannelType]  # Just a default phy, used in BurstStreamBuilder
    CONTINUITY_MODE: ClassVar[BurstContinuity]
    CONTINUITY_COMPATIBLE_BURST_TYPES: ClassVar[set[VDBurstTypes]]
    CONTINUITY_BURST_TYPE: ClassVar[VDBurstTypes]

    # instance variables
    start_time: TDMATime  # Start time object for burst
    rf_carrier: RFCarrier
    burst_type: BurstContent = field(compare=False)  # either traffic, control, or mixed
    phy_channel_type: PhysicalChannelType = field(compare=False)  # The physical RF channel type (CP,TP,UP)
    link_direction: LinkDirection = field(compare=False)  # either DL or UL
    mixed_burst: bool = field(compare=False)  # if the burst has traffic and control type logical channel blocks
    start_ramp_period: int = field(compare=False)  # Variable versions of start/end_guard_bit_period
    end_ramp_period: int = field(compare=False)    # that allow for dynamic ramping based on if we have continuous data
    forced: bool = field(compare=False)

    @property
    def end_time(self) -> TDMATime:
        return self.start_time + self.subslot_width

    def _sort_key(self) -> tuple[TDMATime, RFCarrier]:
        return (self.start_time, self.rf_carrier)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Burst):
            return NotImplemented
        return self._sort_key() < other._sort_key()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Burst):
            return NotImplemented
        return self._sort_key() == other._sort_key()

    def __init__(self, phy_channel: PhysicalChannel, tetra_time: TDMATime | None = None, forced: bool = False):
        if tetra_time is None:
            self.start_time = TDMATime()
        else:
            self.start_time = tetra_time.copy()
        self._validate_class_constants()
        # store runtime state
        self.rf_carrier = phy_channel.carrier
        self.burst_type = BurstContent.BURST_UNKNOWN_TYPE
        self.phy_channel_type = phy_channel.channel_type
        self.forced = forced

        # default; burst building may change later on to True
        self.mixed_burst = False
        # default is the guard delay periods, but burst building may change later on
        self.start_ramp_period = self.start_guard_bit_period
        self.end_ramp_period = self.end_guard_bit_period

        # Validate if the timeslot is permitted for the carrier
        # Note that forced mode applies to time checks only, in this case allowed timeslots despite being a
        # physical channel attribute, is included in the forced scope, meaning it is possible to force this as well
        if not self.forced and self.start_time.timeslot not in phy_channel.allowed_timeslots:
            raise ValueError(f"Initialized burst start time timeslot is: {self.start_time.timeslot}"
                             f" but this is not in phy_channel allowed timeslots: {phy_channel.allowed_timeslots}")

        self._validate_common()

    def _validate_common(self) -> None:
        # TN range checks
        if not 1 <= self.start_time.timeslot <= TDMAFRAME_TIMESLOT_LENGTH:
            raise ValueError(f"TN {self.start_time.timeslot} invalid for {type(self).__name__}")
        # FN range checks
        if not 1 <= self.start_time.frame <= MULTIFRAME_TDMAFRAME_LENGTH:
            raise ValueError(f"FN {self.start_time.frame} invalid for {type(self).__name__}")
        # MN range checks
        if not 1 <= self.start_time.multiframe <= HYPERFRAME_MULTIFRAME_LENGTH:
            raise ValueError(f"MN {self.start_time.multiframe} invalid for {type(self).__name__}")
        # SSN range checks depending on subslot_width
        if not 1 <= self.start_time.subslot <= TIMESLOT_SUBSLOT_LENGTH:
            raise ValueError(f"SSN {self.start_time.subslot} invalid for {type(self).__name__}")
        # Physical channel type allowed
        if self.phy_channel_type not in self.ALLOWED_PHY:
            raise ValueError(f"Phy {self.phy_channel_type} invalid for {type(self).__name__}")

        if self.CONTINUITY_MODE in (BurstContinuity.OPTIONAL, BurstContinuity.REQUIRED):
            if len(self.CONTINUITY_COMPATIBLE_BURST_TYPES) == 0:
                raise ValueError(f"Burst CONTINUITY_MODE is: {self.CONTINUITY_MODE},"
                                 " expected CONTINUITY_COMPATIBLE_BURST_TYPES set to contain atleast 1 type but found"
                                 f" set with length: {len(self.CONTINUITY_COMPATIBLE_BURST_TYPES)}")
        elif self.CONTINUITY_MODE == BurstContinuity.ISOLATED:
            if len(self.CONTINUITY_COMPATIBLE_BURST_TYPES) != 0:
                raise ValueError(f"Burst CONTINUITY_MODE is: {self.CONTINUITY_MODE},"
                                 " expected CONTINUITY_COMPATIBLE_BURST_TYPES set to be empty but found"
                                 f" set with length: {len(self.CONTINUITY_COMPATIBLE_BURST_TYPES)}")

        if self.DEFAULT_PHY not in self.ALLOWED_PHY:
            raise ValueError(f"Burst DEFAULT_PHY was set to: {self.DEFAULT_PHY}, but this type is not found in:"
                             f" ALLOWED_PHY set of: {self.ALLOWED_PHY}")

    def _validate_class_constants(self) -> None:
        required_vars = ["sn_max", "start_guard_bit_period", "end_guard_bit_period",
                         "subslot_width", "link_direction", "ALLOWED_PHY"]
        for name in required_vars:
            if not hasattr(type(self), name):
                raise TypeError(f"{type(self).__name__} missing class constant {name}")

    def __deepcopy__(self, memo: dict) -> Self:  # type: ignore
        # Recreate the physical channel using the carrier (note carrier holds all important data for phy channel)
        # since it is not contained within the original burst, but all important data is (rf_carrier, and phy_type)
        phy_channel = PhysicalChannel(channel_type=self.phy_channel_type, carrier=self.rf_carrier)

        # Simulation null bursts have a dynamic link direction, assigned usally from schedular
        if isinstance(self, (SimulationNonActiveTxBurst, SimulationNonActiveTxSubslotBurst)):
            new_burst = type(self)(phy_channel, tetra_time=self.start_time,
                                   forced=self.forced, link_direction=self.link_direction)

        else:
            new_burst = type(self)(phy_channel, tetra_time=self.start_time, forced=self.forced)  # type: ignore

        # register the copy with memo dict passed around for deepcopy, this is support to prevent recursive copy issues
        # see https://zetcode.com/python/dunder-deepcopy/ for more info on memos
        # need to set it before refering to current object attributes below
        memo[id(self)] = new_burst

        # Restore runtime burst configuration
        new_burst.burst_type = self.burst_type
        new_burst.mixed_burst = self.mixed_burst
        new_burst.start_ramp_period = self.start_ramp_period
        new_burst.end_ramp_period = self.end_ramp_period

        return new_burst  # type: ignore


###################################################################################################


class ControlUplink(Burst):
    __slots__ = ()
    sn_max = 103*2
    start_guard_bit_period = 34
    end_guard_bit_period = 15
    subslot_width = 1
    link_direction = LinkDirection.UPLINK

    ALLOWED_PHY = {PhysicalChannelType.CONTROL_CHANNEL, PhysicalChannelType.TRAFFIC_CHANNEL}
    DEFAULT_PHY = PhysicalChannelType.CONTROL_CHANNEL
    CONTINUITY_MODE = BurstContinuity.ISOLATED
    CONTINUITY_COMPATIBLE_BURST_TYPES = set()
    CONTINUITY_BURST_TYPE = VDBurstTypes.CONTROL_UPLINK_BURST

    def construct_burst_sequence(self, input_logical_ch_ssn1: SCH_HU | LogicalChannelVD,
                                 ramp_up_down_state: tuple[bool, bool] = (True, True)) -> NDArray[uint8]:
        self.burst_type = BurstContent.BURST_CONTROL_TYPE
        # Must verify specific non-common TN/FN based on physical channel
        if self.phy_channel_type == PhysicalChannelType.CONTROL_CHANNEL:
            if not 1 <= self.start_time.frame <= MULTIFRAME_TDMAFRAME_LENGTH and not self.forced:
                raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}, FN {self.start_time.frame}"
                                 f" invalid for ssn{self.start_time.subslot}: {input_logical_ch_ssn1.channel}")
        elif self.phy_channel_type == PhysicalChannelType.TRAFFIC_CHANNEL:
            if self.start_time.frame != CONTROL_FRAME_NUMBER and not self.forced:
                raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}, FN {self.start_time.frame}"
                                 f" invalid for ssn{self.start_time.subslot}: {input_logical_ch_ssn1.channel}")
        # runtime check to verify channel type
        if input_logical_ch_ssn1.channel != ChannelName.SCH_HU_CHANNEL and not self.forced:
            raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type},"
                             f" invalid ssn of {input_logical_ch_ssn1.channel}")
        # Build the burst
        d = self.start_guard_bit_period
        burst_bit_seq = empty(shape=(self.sn_max)+d+self.end_guard_bit_period, dtype=uint8)
        burst_bit_seq[:d] = zeros(shape=self.start_guard_bit_period, dtype=uint8)   # guard period
        burst_bit_seq[d:4+d] = TAIL_BITS
        burst_bit_seq[d+4:88+d] = input_logical_ch_ssn1.type_5_blocks[0][:84]
        burst_bit_seq[d+88:118+d] = EXTENDED_TRAINING_SEQUENCE
        burst_bit_seq[d+118:202+d] = input_logical_ch_ssn1.type_5_blocks[0][84:168]
        burst_bit_seq[d+202:206+d] = TAIL_BITS
        burst_bit_seq[206+d:255] = zeros(shape=self.end_guard_bit_period, dtype=uint8)  # guard period
        return burst_bit_seq

    def deconstuct_burst_sequence(self) -> None:

        raise NotImplementedError

###################################################################################################


class NormalUplinkBurst(Burst):
    __slots__ = ()
    sn_max = 231*2
    start_guard_bit_period = 34
    end_guard_bit_period = 14
    subslot_width = 2
    link_direction = LinkDirection.UPLINK

    ALLOWED_PHY = {PhysicalChannelType.CONTROL_CHANNEL, PhysicalChannelType.TRAFFIC_CHANNEL}
    DEFAULT_PHY = PhysicalChannelType.TRAFFIC_CHANNEL
    CONTINUITY_MODE = BurstContinuity.OPTIONAL
    CONTINUITY_COMPATIBLE_BURST_TYPES = {VDBurstTypes.NORMAL_UPLINK_BURST}
    CONTINUITY_BURST_TYPE = VDBurstTypes.NORMAL_UPLINK_BURST

    def construct_burst_sequence(self, input_logical_ch_bkn1: TrafficChannel | SCH_F | STCH | LogicalChannelVD,
                                 input_logical_ch_bkn2: TrafficChannel | STCH | LogicalChannelVD | None = None,
                                 ramp_up_down_state: tuple[bool, bool] = (True, True)) -> NDArray[uint8]:

        bkn1 = input_logical_ch_bkn1.channel_type
        bkn2 = None if input_logical_ch_bkn2 is None else input_logical_ch_bkn2.channel_type
        if input_logical_ch_bkn1.channel not in (ChannelName.TCH_2_4_CHANNEL, ChannelName.TCH_4_8_CHANNEL,
                                                 ChannelName.TCH_7_2_CHANNEL, ChannelName.TCH_S_CHANNEL,
                                                 ChannelName.SCH_F_CHANNEL, ChannelName.STCH_CHANNEL):
            raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                             f" invalid bkn1:{input_logical_ch_bkn1.channel}")
        if (input_logical_ch_bkn2 is not None
            and input_logical_ch_bkn2.channel not in (ChannelName.TCH_2_4_CHANNEL, ChannelName.TCH_4_8_CHANNEL,
                                                      ChannelName.TCH_7_2_CHANNEL, ChannelName.TCH_S_CHANNEL,
                                                      ChannelName.STCH_CHANNEL)):

            raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                             f" invalid bkn2:{input_logical_ch_bkn2.channel}")
        training_seq_index = 0  # Depending on composition of burst, we use a different training sequence either 1 or 2

        match (bkn1, bkn2):
            case (ChannelKind.TRAFFIC_TYPE, None):
                # Pure TCH on TP with FN:[1,17]
                self.mixed_burst = False
                self.burst_type = BurstContent.BURST_TRAFFIC_TYPE
                training_seq_index = 0
                if self.phy_channel_type != PhysicalChannelType.TRAFFIC_CHANNEL:
                    raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                                     f" invalid for bkn1:{bkn1} bkn2:{bkn2} (expected TP)")
                if not 1 <= self.start_time.frame < MULTIFRAME_TDMAFRAME_LENGTH and not self.forced:
                    raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                                     f", FN {self.start_time.frame} invalid for bkn1:{bkn1} bkn2:{bkn2}")

            case (ChannelKind.CONTROL_TYPE, None):
                # Pure SCH/F on CP with FN:[1,18] or on TP with FN:18
                self.mixed_burst = False
                self.burst_type = BurstContent.BURST_CONTROL_TYPE
                training_seq_index = 0
                if self.phy_channel_type == PhysicalChannelType.CONTROL_CHANNEL:
                    if not 1 <= self.start_time.frame <= MULTIFRAME_TDMAFRAME_LENGTH and not self.forced:
                        raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                                         f", FN {self.start_time.frame} invalid for bkn1:{bkn1} bkn2:{bkn2}")
                elif self.phy_channel_type == PhysicalChannelType.TRAFFIC_CHANNEL:
                    if self.start_time.frame != CONTROL_FRAME_NUMBER and not self.forced:
                        raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                                         f", FN {self.start_time.frame} invalid for bkn1:{bkn1} bkn2:{bkn2}")
                else:
                    raise ValueError(f"For {self.__class__.__name__}, phy {self.phy_channel_type}"
                                     f", invalid for bkn1:{bkn1} bkn2:{bkn2}")

            case (ChannelKind.CONTROL_TYPE, ChannelKind.TRAFFIC_TYPE):
                # BKN1 stolen for STCH on TP with FN:[1,17], and BKN2 as TCH
                self.mixed_burst = True
                self.burst_type = BurstContent.BURST_TRAFFIC_TYPE
                training_seq_index = 1
                if self.phy_channel_type != PhysicalChannelType.TRAFFIC_CHANNEL:
                    raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                                     f" invalid for bkn1:{bkn1} bkn2:{bkn2} (expected TP)")
                if not 1 <= self.start_time.frame < MULTIFRAME_TDMAFRAME_LENGTH and not self.forced:
                    raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                                     f", FN {self.start_time.frame} invalid for bkn1:{bkn1} bkn2:{bkn2}")

            case (ChannelKind.CONTROL_TYPE, _):
                if bkn2 == ChannelKind.CONTROL_TYPE:
                    if input_logical_ch_bkn2 is not None:
                        if input_logical_ch_bkn2.channel != input_logical_ch_bkn1.channel:
                            raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                                             f" invalid combination bkn1:{bkn1} bkn2:{bkn2}")

                    # BKN1 and BKN2 stolen for STCH on TP with FN:[1,17]
                    self.mixed_burst = True
                    self.burst_type = BurstContent.BURST_TRAFFIC_TYPE
                    training_seq_index = 1
                    if self.phy_channel_type != PhysicalChannelType.TRAFFIC_CHANNEL:
                        raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                                         f" invalid for bkn1:{bkn1} bkn2:{bkn2} (expected TP)")
                    if not 1 <= self.start_time.frame < MULTIFRAME_TDMAFRAME_LENGTH and not self.forced:
                        raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                                         f", FN {self.start_time.frame} invalid for bkn1:{bkn1} bkn2:{bkn2}")
                else:
                    # Invalid combo of channels
                    raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                                     f" invalid for bkn1:{bkn1} bkn2:{bkn2}")
            case _:
                # Invalid combo of channels
                raise ValueError(f"For {type(self).__name__}, invalid combination bkn1:{bkn1} bkn2:{bkn2}")

        # Build the burst
        d = self.start_guard_bit_period
        burst_bit_seq = empty(shape=(self.sn_max)+d+self.end_guard_bit_period, dtype=uint8)

        burst_bit_seq[d:4+d] = TAIL_BITS
        burst_bit_seq[d+4:220+d] = input_logical_ch_bkn1.type_5_blocks[0][:216]
        burst_bit_seq[d+220:242+d] = NORMAL_TRAINING_SEQUENCE[training_seq_index]
        if input_logical_ch_bkn2 is not None and self.mixed_burst:
            burst_bit_seq[d+242:458+d] = input_logical_ch_bkn2.type_5_blocks[0][:216]
        else:
            burst_bit_seq[d+242:458+d] = input_logical_ch_bkn1.type_5_blocks[0][216:432]
        burst_bit_seq[d+458:462+d] = TAIL_BITS

        # must add guard period training sequence if there is no ramping at the start
        if ramp_up_down_state[0]:
            burst_bit_seq[:d] = zeros(shape=self.start_guard_bit_period, dtype=uint8)
            self.start_ramp_period = d
        else:
            # add preceding bits per 9.4.5.3
            burst_bit_seq[:30] = EXTENDED_TRAINING_SEQUENCE
            burst_bit_seq[30:32] = TAIL_BITS[2:]
            # Insert phase adjustment bits f
            burst_bit_seq[32:d] = calculate_phase_adjustment_bits(burst_bit_seq,
                                                                  PHASE_ADJUSTMENT_SYMBOL_RANGE["f"], d)
            self.start_ramp_period = 0
        # must add guard period training sequence if there is no ramping at the end
        if ramp_up_down_state[1]:
            burst_bit_seq[462+d:510] = zeros(shape=self.end_guard_bit_period, dtype=uint8)
            self.end_ramp_period = TIMESLOT_BIT_LENGTH - (462+d)
        else:
            # add following bits per 9.4.5.3
            # Insert phase adjustment bits f
            burst_bit_seq[462+d:464+d] = calculate_phase_adjustment_bits(burst_bit_seq,
                                                                         PHASE_ADJUSTMENT_SYMBOL_RANGE["e"], d)
            burst_bit_seq[464+d:466+d] = TAIL_BITS[:2]
            burst_bit_seq[466+d:510] = NORMAL_TRAINING_SEQUENCE[2][0:10]
            self.end_ramp_period = 0

        return burst_bit_seq

    def deconstuct_burst_sequence(self) -> None:

        raise NotImplementedError

###################################################################################################


class DownlinkHost(Protocol):
    # host protocol for the mixin to satisfy typing for both normal and synchronous downlink mixins
    phy_channel_type: PhysicalChannelType
    start_time: TDMATime
    forced: bool


class NormalDownlinkMixin:

    def _norm_bkin(self, logical_ch: LogicalChannelVD) -> str:
        return (logical_ch.channel_type if logical_ch.channel_type == ChannelKind.TRAFFIC_TYPE
                else logical_ch.channel)

    def _validate_normal_downlink_mapping(self: DownlinkHost, bkn1: str,
                                          bkn2: str | None) -> tuple[BurstContent, bool, int]:
        """
        Validates (bkn1, bkn2) for normal downlink burst usage across CP/TP/UP
        and returns:
            (burst_type: BurstContent, mixedBurst: bool, training_seq_index: int)
        """
        if bkn2 is None:
            if bkn1 not in (ChannelKind.TRAFFIC_TYPE, ChannelName.SCH_F_CHANNEL):
                raise ValueError(
                    f"For {type(self).__name__}, bkn2 is None but bkn1:{bkn1} is not in "
                    f"({ChannelKind.TRAFFIC_TYPE}, {ChannelName.SCH_F_CHANNEL})"
                    )

        match (bkn1, bkn2):
            case (ChannelKind.TRAFFIC_TYPE, None):
                # Pure TCH on TP with FN:[1,17]
                if self.phy_channel_type != PhysicalChannelType.TRAFFIC_CHANNEL:
                    raise ValueError(
                        f"For {type(self).__name__}, phy {self.phy_channel_type} invalid for pure TCH (expected TP). "
                        f"bkn1:{bkn1} bkn2:{bkn2}")
                if not 1 <= self.start_time.frame < MULTIFRAME_TDMAFRAME_LENGTH and not self.forced:
                    raise ValueError(
                        f"For {type(self).__name__}, FN {self.start_time.frame} invalid for pure TCH on TP "
                        f"(expected 1..{MULTIFRAME_TDMAFRAME_LENGTH-1}).")
                return (BurstContent.BURST_TRAFFIC_TYPE, False, 0)

            case (ChannelName.SCH_F_CHANNEL, None):
                # Pure SCH/F on CP with FN:[1,18] or on TP with FN:18
                if self.phy_channel_type == PhysicalChannelType.TRAFFIC_CHANNEL:
                    if self.start_time.frame != CONTROL_FRAME_NUMBER and not self.forced:
                        raise ValueError(
                            f"For {type(self).__name__}, FN {self.start_time.frame} invalid for SCH/F on TP "
                            f"(expected control frame {CONTROL_FRAME_NUMBER}).")
                elif self.phy_channel_type == PhysicalChannelType.CONTROL_CHANNEL:
                    if not 1 <= self.start_time.frame < MULTIFRAME_TDMAFRAME_LENGTH and not self.forced:
                        raise ValueError(
                            f"For {type(self).__name__}, FN {self.start_time.frame} invalid for SCH/F on CP "
                            f"(expected 1..{MULTIFRAME_TDMAFRAME_LENGTH-1}).")
                else:
                    raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                                     f" invalid for bkn1:{bkn1} bkn2:{bkn2}")
                return (BurstContent.BURST_CONTROL_TYPE, False, 0)

            case (ChannelName.STCH_CHANNEL, ChannelKind.TRAFFIC_TYPE):
                # BKN1 stolen for STCH on TP FN:[1,17], BKN2 as TCH
                if self.phy_channel_type != PhysicalChannelType.TRAFFIC_CHANNEL:
                    raise ValueError(
                        f"For {type(self).__name__}, phy {self.phy_channel_type} invalid for STCH+TCH (expected TP). "
                        f"bkn1:{bkn1} bkn2:{bkn2}")
                if not 1 <= self.start_time.frame < MULTIFRAME_TDMAFRAME_LENGTH and not self.forced:
                    raise ValueError(
                        f"For {type(self).__name__}, FN {self.start_time.frame} invalid for STCH+TCH on TP "
                        f"(expected 1..{MULTIFRAME_TDMAFRAME_LENGTH-1}).")
                return (BurstContent.BURST_MIXED_TYPE, True, 1)

            case (ChannelName.STCH_CHANNEL, _):
                if bkn2 == ChannelName.STCH_CHANNEL:
                    # BKN1 and BKN2 stolen for STCH on TP FN:[1,17]
                    if self.phy_channel_type != PhysicalChannelType.TRAFFIC_CHANNEL:
                        raise ValueError(
                            f"For {type(self).__name__}, phy {self.phy_channel_type} invalid for STCH+STCH "
                            f"(expected TP). bkn1:{bkn1} bkn2:{bkn2}"
                        )
                    if not 1 <= self.start_time.frame < MULTIFRAME_TDMAFRAME_LENGTH and not self.forced:
                        raise ValueError(
                            f"For {type(self).__name__}, FN {self.start_time.frame} invalid for STCH+STCH on TP "
                            f"(expected 1..{MULTIFRAME_TDMAFRAME_LENGTH-1}).")
                    return (BurstContent.BURST_MIXED_TYPE, True, 1)

                raise ValueError(f"For {type(self).__name__}, invalid combination bkn1:{bkn1} bkn2:{bkn2}")

            case (ChannelName.SCH_HD_CHANNEL, ChannelName.BNCH_CHANNEL):
                # SCH/HD + BNCH on TP FN:18 or CP FN:[1,18]
                if self.phy_channel_type == PhysicalChannelType.TRAFFIC_CHANNEL:
                    if self.start_time.frame != CONTROL_FRAME_NUMBER and not self.forced:
                        raise ValueError(
                            f"For {type(self).__name__}, FN {self.start_time.frame} invalid for SCH/HD+BNCH on TP "
                            f"(expected control frame {CONTROL_FRAME_NUMBER}).")
                    if ((self.start_time.multiframe + self.start_time.timeslot) % 4) != 1 and not self.forced:
                        raise ValueError(
                            f"For {type(self).__name__}, (MN+TN)%4 != 1 for SCH/HD+BNCH on TP "
                            f"(MN={self.start_time.multiframe}, TN={self.start_time.timeslot}).")
                elif self.phy_channel_type == PhysicalChannelType.CONTROL_CHANNEL:
                    if not 1 <= self.start_time.frame <= MULTIFRAME_TDMAFRAME_LENGTH and not self.forced:
                        raise ValueError(
                            f"For {type(self).__name__}, FN {self.start_time.frame} invalid for SCH/HD+BNCH on CP "
                            f"(expected 1..{MULTIFRAME_TDMAFRAME_LENGTH}).")
                    if self.start_time.frame == CONTROL_FRAME_NUMBER:
                        if ((self.start_time.multiframe + self.start_time.timeslot) % 4) != 1 and not self.forced:
                            raise ValueError(
                                f"For {type(self).__name__}, (MN+TN)%4 != 1 for SCH/HD+BNCH on CP control frame "
                                f"(MN={self.start_time.multiframe}, TN={self.start_time.timeslot}).")
                else:
                    raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                                     f" invalid for bkn1:{bkn1} bkn2:{bkn2}")
                return (BurstContent.BURST_CONTROL_TYPE, True, 1)

            case (ChannelName.SCH_HD_CHANNEL, ChannelName.BLCH_CHANNEL):
                # SCH/HD + BLCH on TP FN:18 or CP/UP FN:[1,18]
                if self.phy_channel_type == PhysicalChannelType.TRAFFIC_CHANNEL:
                    if self.start_time.frame != CONTROL_FRAME_NUMBER and not self.forced:
                        raise ValueError(
                            f"For {type(self).__name__}, FN {self.start_time.frame} invalid for SCH/HD+BLCH on TP "
                            f"(expected control frame {CONTROL_FRAME_NUMBER}).")
                elif self.phy_channel_type in (PhysicalChannelType.CONTROL_CHANNEL, PhysicalChannelType.UNASGN_CHANNEL):
                    if not 1 <= self.start_time.frame <= MULTIFRAME_TDMAFRAME_LENGTH and not self.forced:
                        raise ValueError(
                            f"For {type(self).__name__}, FN {self.start_time.frame} invalid for SCH/HD+BLCH on "
                            f"{self.phy_channel_type} (expected 1..{MULTIFRAME_TDMAFRAME_LENGTH}).")
                else:
                    raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                                     f" invalid for bkn1:{bkn1} bkn2:{bkn2}")
                return (BurstContent.BURST_CONTROL_TYPE, True, 1)

            case (ChannelName.SCH_HD_CHANNEL, _):
                if bkn2 == ChannelName.SCH_HD_CHANNEL:
                    # SCH/HD + SCH/HD on TP FN:18 or CP/UP FN:[1,18]
                    if self.phy_channel_type == PhysicalChannelType.TRAFFIC_CHANNEL:
                        if self.start_time.frame != CONTROL_FRAME_NUMBER and not self.forced:
                            raise ValueError(
                                f"For {type(self).__name__}, FN {self.start_time.frame} invalid for SCH/HD+SCH/HD on TP"
                                f" (expected control frame {CONTROL_FRAME_NUMBER})."
                            )
                    elif self.phy_channel_type in (PhysicalChannelType.CONTROL_CHANNEL,
                                                   PhysicalChannelType.UNASGN_CHANNEL):
                        if not 1 <= self.start_time.frame <= MULTIFRAME_TDMAFRAME_LENGTH and not self.forced:
                            raise ValueError(
                                f"For {type(self).__name__}, FN {self.start_time.frame} invalid for SCH/HD+SCH/HD on "
                                f"{self.phy_channel_type} (expected 1..{MULTIFRAME_TDMAFRAME_LENGTH}).")
                    else:
                        raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                                         f" invalid for bkn1:{bkn1} bkn2:{bkn2}")
                    return (BurstContent.BURST_CONTROL_TYPE, True, 1)

                raise ValueError(f"For {type(self).__name__}, invalid combination bkn1:{bkn1} bkn2:{bkn2}")

            case _:
                raise ValueError(f"For {type(self).__name__}, invalid combination of {bkn1} and {bkn2}")

###################################################################################################


class NormalContDownlinkBurst(NormalDownlinkMixin, Burst):
    __slots__ = ()
    sn_max = 255*2
    start_guard_bit_period = 12
    end_guard_bit_period = 10
    subslot_width = 2
    link_direction = LinkDirection.DOWNLINK

    ALLOWED_PHY = {PhysicalChannelType.CONTROL_CHANNEL, PhysicalChannelType.TRAFFIC_CHANNEL,
                   PhysicalChannelType.UNASGN_CHANNEL}
    DEFAULT_PHY = PhysicalChannelType.TRAFFIC_CHANNEL
    CONTINUITY_MODE = BurstContinuity.REQUIRED
    CONTINUITY_COMPATIBLE_BURST_TYPES = {VDBurstTypes.CONT_NORMAL_DOWNLINK_BURST,
                                         VDBurstTypes.CONT_SYNCH_DOWNLINK_BURST}
    CONTINUITY_BURST_TYPE = VDBurstTypes.CONT_NORMAL_DOWNLINK_BURST

    phy_channel_type: PhysicalChannelType

    def construct_burst_sequence(self, input_logical_ch_bkn1: TrafficChannel | SCH_F | STCH | SCH_HD | LogicalChannelVD,
                                 input_logical_ch_bbk: AACH | LogicalChannelVD,
                                 input_logical_ch_bkn2: TrafficChannel | BLCH | BNCH
                                 | STCH | SCH_HD | LogicalChannelVD | None = None,
                                 ramp_up_down_state: tuple[bool, bool] = (False, False)) -> NDArray[uint8]:
        # If bkn1 is control, we care about the specific channel type, if it is traffic we dont care for bkn1
        bkn1 = self._norm_bkin(input_logical_ch_bkn1)
        bkn2 = None if input_logical_ch_bkn2 is None else self._norm_bkin(input_logical_ch_bkn2)

        if input_logical_ch_bbk.channel != ChannelName.AACH_CHANNEL:
            raise ValueError(f"Passed broadcast block is invalid for {type(self).__name__} expected"
                             f" {ChannelName.AACH_CHANNEL}")

        burst_type, multiple_logical_ch_state, tsi = self._validate_normal_downlink_mapping(bkn1, bkn2)
        self.burst_type = burst_type
        self.mixed_burst = multiple_logical_ch_state
        training_seq_index = tsi

        # Build the burst
        burst_bit_seq = empty(shape=(self.sn_max), dtype=uint8)
        if ramp_up_down_state[0]:
            # if we are ramp up (TRUE), it means that this is the first burst
            burst_bit_seq[:12] = zeros(shape=self.start_guard_bit_period, dtype=uint8)
            self.start_ramp_period = self.start_guard_bit_period
        else:
            # other we are continuous (or we are ramping down add preceding bits per 9.4.5.1 - Table 28)
            burst_bit_seq[:12] = NORMAL_TRAINING_SEQUENCE[2][10:22]
            self.start_ramp_period = 0

        # temporarily skip phase adjustment bits a - [12:14]
        burst_bit_seq[14:230] = input_logical_ch_bkn1.type_5_blocks[0][:216]
        burst_bit_seq[230:244] = input_logical_ch_bbk.type_5_blocks[0][:14]
        burst_bit_seq[244:266] = NORMAL_TRAINING_SEQUENCE[training_seq_index][:22]
        burst_bit_seq[266:282] = input_logical_ch_bbk.type_5_blocks[0][14:30]
        if input_logical_ch_bkn2 is not None and self.mixed_burst:
            burst_bit_seq[282:498] = input_logical_ch_bkn2.type_5_blocks[0][:216]
        else:
            burst_bit_seq[282:498] = input_logical_ch_bkn1.type_5_blocks[0][216:432]
        # temporarily skip phase adjustment bits b - [498:500]
        if ramp_up_down_state[1]:
            # if we are ramp down (TRUE), it means that this is the last burst we are ramping down
            burst_bit_seq[500:510] = zeros(shape=self.end_guard_bit_period, dtype=uint8)
            self.end_ramp_period = self.end_guard_bit_period
        else:
            # otherwise we are continuous (or we are have ramped up add preceding bits per 9.4.5.1 - Table 27)
            burst_bit_seq[500:510] = NORMAL_TRAINING_SEQUENCE[2][0:10]
            self.end_ramp_period = 0

        # Now insert phase adjustment bits
        burst_bit_seq[12:14] = calculate_phase_adjustment_bits(burst_bit_seq, PHASE_ADJUSTMENT_SYMBOL_RANGE['a'], 0)
        burst_bit_seq[498:500] = calculate_phase_adjustment_bits(burst_bit_seq, PHASE_ADJUSTMENT_SYMBOL_RANGE['b'], 0)

        return burst_bit_seq

    def deconstuct_burst_sequence(self) -> None:
        raise NotImplementedError

###################################################################################################


class NormalDiscontDownlinkBurst(NormalDownlinkMixin, Burst):
    __slots__ = ()
    sn_max = 246*2
    start_guard_bit_period = 10
    end_guard_bit_period = 8
    subslot_width = 2
    link_direction = LinkDirection.DOWNLINK

    ALLOWED_PHY = {PhysicalChannelType.CONTROL_CHANNEL, PhysicalChannelType.TRAFFIC_CHANNEL,
                   PhysicalChannelType.UNASGN_CHANNEL}
    DEFAULT_PHY = PhysicalChannelType.TRAFFIC_CHANNEL
    CONTINUITY_MODE = BurstContinuity.OPTIONAL
    CONTINUITY_COMPATIBLE_BURST_TYPES = {VDBurstTypes.DISCONT_NORMAL_DOWNLINK_BURST,
                                         VDBurstTypes.DISCONT_SYNCH_DOWNLINK_BURST}
    CONTINUITY_BURST_TYPE = VDBurstTypes.DISCONT_NORMAL_DOWNLINK_BURST

    phy_channel_type: PhysicalChannelType

    def construct_burst_sequence(self, input_logical_ch_bkn1: TrafficChannel | SCH_F | STCH | SCH_HD | LogicalChannelVD,
                                 input_logical_ch_bbk: AACH | LogicalChannelVD,
                                 input_logical_ch_bkn2: TrafficChannel | BLCH | BNCH
                                 | STCH | SCH_HD | LogicalChannelVD | None = None,
                                 ramp_up_down_state: tuple[bool, bool] = (True, True)) -> NDArray[uint8]:
        # If bkn1 is control, we care about the specific channel type, if it is traffic we dont care for bkn1
        bkn1 = self._norm_bkin(input_logical_ch_bkn1)
        bkn2 = None if input_logical_ch_bkn2 is None else self._norm_bkin(input_logical_ch_bkn2)

        if input_logical_ch_bbk.channel != ChannelName.AACH_CHANNEL:
            raise ValueError(f"Passed broadcast block is invalid for {type(self).__name__} expected"
                             f" {ChannelName.AACH_CHANNEL}")
        burst_type, multiple_logical_ch_state, tsi = self._validate_normal_downlink_mapping(bkn1, bkn2)
        self.burst_type = burst_type
        self.mixed_burst = multiple_logical_ch_state
        training_seq_index = tsi
        # Build the burst
        d = self.start_guard_bit_period
        burst_bit_seq = empty(shape=(self.sn_max)+d+self.end_guard_bit_period, dtype=uint8)

        burst_bit_seq[d:2+d] = NORMAL_TRAINING_SEQUENCE[2][20:22]
        # temporarily skip phase adjustment bits g - [d+2:4+d]
        burst_bit_seq[d+4:220+d] = input_logical_ch_bkn1.type_5_blocks[0][:216]
        burst_bit_seq[d+220:234+d] = input_logical_ch_bbk.type_5_blocks[0][:14]
        burst_bit_seq[d+234:256+d] = NORMAL_TRAINING_SEQUENCE[training_seq_index][:22]
        burst_bit_seq[d+256:272+d] = input_logical_ch_bbk.type_5_blocks[0][14:30]
        if input_logical_ch_bkn2 is not None and self.mixed_burst:
            burst_bit_seq[d+272:488+d] = input_logical_ch_bkn2.type_5_blocks[0][:216]
        else:
            burst_bit_seq[d+272:488+d] = input_logical_ch_bkn1.type_5_blocks[0][216:432]
        # temporarily skip phase adjustment bits h - [d+488:490+d]
        burst_bit_seq[d+490:492+d] = NORMAL_TRAINING_SEQUENCE[2][:2]
        # Now insert phase adjustment bits
        burst_bit_seq[d+2:4+d] = calculate_phase_adjustment_bits(burst_bit_seq,
                                                                 PHASE_ADJUSTMENT_SYMBOL_RANGE['g'], d)
        burst_bit_seq[d+488:490+d] = calculate_phase_adjustment_bits(burst_bit_seq,
                                                                     PHASE_ADJUSTMENT_SYMBOL_RANGE['h'], d)
        # must add guard period training sequence if there is no ramping at the start
        if ramp_up_down_state[0]:
            burst_bit_seq[:d] = zeros(shape=self.start_guard_bit_period, dtype=uint8)
            self.start_ramp_period = d
        else:
            # add preceding bits per 9.4.5.2
            burst_bit_seq[:d] = NORMAL_TRAINING_SEQUENCE[2][10:20]
            self.start_ramp_period = 0
        # must add guard period training sequence if there is no ramping at the end
        if ramp_up_down_state[1]:
            burst_bit_seq[492+d:510] = zeros(shape=self.end_guard_bit_period, dtype=uint8)
            self.end_ramp_period = TIMESLOT_BIT_LENGTH - (492+d)
        else:
            # add following bits per 9.4.5.2
            burst_bit_seq[492+d:510] = NORMAL_TRAINING_SEQUENCE[2][2:10]
            self.end_ramp_period = 0
        return burst_bit_seq

    def deconstuct_burst_sequence(self) -> None:
        raise NotImplementedError

###################################################################################################


class SynchronousDownlinkMixin:

    def _validate_normal_downlink_mapping(self: DownlinkHost, bkn1: str,
                                          bkn2: str | None) -> tuple[BurstContent, bool]:
        """
        Validates (bkn1, bkn2) for synchronous downlink burst usage across CP/TP/UP
        and returns:
            (burst_type: BurstContent, mixedBurst: bool, training_seq_index: int)
        """

        if bkn1 not in (ChannelName.BSCH_CHANNEL, ChannelName.SCH_HD_CHANNEL):
            raise ValueError(f"For {type(self).__name__}, invalid bkn1:{bkn1} for synchronous downlink")
        if bkn2 not in (ChannelName.SCH_HD_CHANNEL, ChannelName.BNCH_CHANNEL, ChannelName.BLCH_CHANNEL):
            raise ValueError(f"For {type(self).__name__}, invalid bkn2:{bkn2} for synchronous downlink")
        burst_type = BurstContent.BURST_CONTROL_TYPE
        mixed = True

        match (bkn1, bkn2):
            case (ChannelName.BSCH_CHANNEL, ChannelName.SCH_HD_CHANNEL):
                # BSCH in BKN1, SCH/HD (or BLCH replacing SCH/HD) in BKN2
                # Valid on TP or CP, with control-frame timing and (MN+TN)%4==3
                if self.phy_channel_type in (PhysicalChannelType.TRAFFIC_CHANNEL, PhysicalChannelType.CONTROL_CHANNEL):
                    if self.start_time.frame != CONTROL_FRAME_NUMBER and not self.forced:
                        raise ValueError(
                            f"For {type(self).__name__}, FN {self.start_time.frame} invalid for "
                            f"phy {self.phy_channel_type} bkn1:{bkn1} bkn2:{bkn2} (expected control frame)"
                        )
                    if ((self.start_time.multiframe + self.start_time.timeslot) % 4) != 3 and not self.forced:
                        raise ValueError(
                            f"For {type(self).__name__}, (MN+TN)%4 != 3 for bkn1:{bkn1} bkn2:{bkn2} "
                            f"(MN={self.start_time.multiframe}, TN={self.start_time.timeslot})"
                        )
                else:
                    raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                                     f" invalid for bkn1:{bkn1} bkn2:{bkn2}")
                return (burst_type, mixed)
            case (ChannelName.BSCH_CHANNEL, ChannelName.BLCH_CHANNEL):
                # BSCH in BKN1, SCH/HD (or BLCH replacing SCH/HD) in BKN2
                # Valid on TP or CP, with control-frame timing and (MN+TN)%4==3
                if self.phy_channel_type in (PhysicalChannelType.TRAFFIC_CHANNEL, PhysicalChannelType.CONTROL_CHANNEL):
                    if self.start_time.frame != CONTROL_FRAME_NUMBER and not self.forced:
                        raise ValueError(
                            f"For {type(self).__name__}, FN {self.start_time.frame} "
                            f"invalid for phy {self.phy_channel_type} bkn1:{bkn1} bkn2:{bkn2} (expected control frame)"
                        )
                    if ((self.start_time.multiframe + self.start_time.timeslot) % 4) != 3 and not self.forced:
                        raise ValueError(
                            f"For {type(self).__name__}, (MN+TN)%4 != 3 for bkn1:{bkn1} bkn2:{bkn2} "
                            f"(MN={self.start_time.multiframe}, TN={self.start_time.timeslot})"
                        )
                else:
                    raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                                     f" invalid for bkn1:{bkn1} bkn2:{bkn2}")
                return (burst_type, mixed)

            case (ChannelName.BSCH_CHANNEL, ChannelName.BNCH_CHANNEL):
                # BSCH in BKN1, BNCH in BKN2: only permitted on UP, FN:[1..18]
                if self.phy_channel_type != PhysicalChannelType.UNASGN_CHANNEL:
                    raise ValueError(
                        f"For {type(self).__name__}, phy {self.phy_channel_type} invalid for bkn1:{bkn1} bkn2:{bkn2} "
                        f"(expected UNASGN/UP)"
                    )
                if not 1 <= self.start_time.frame <= MULTIFRAME_TDMAFRAME_LENGTH and not self.forced:
                    raise ValueError(f"For {type(self).__name__}, FN {self.start_time.frame}"
                                     f" invalid for UP bkn1:{bkn1} bkn2:{bkn2}")
                return (burst_type, mixed)

            case (ChannelName.SCH_HD_CHANNEL, ChannelName.BNCH_CHANNEL):
                # SCH/HD in BKN1, BNCH in BKN2:
                # - on TP: FN == control frame and (MN+TN)%4==1
                # - on CP: FN:[1..18], and if FN==control frame then (MN+TN)%4==1
                if self.phy_channel_type == PhysicalChannelType.TRAFFIC_CHANNEL:
                    if self.start_time.frame != CONTROL_FRAME_NUMBER and not self.forced:
                        raise ValueError(f"For {type(self).__name__}, FN {self.start_time.frame}"
                                         f" invalid for TP bkn1:{bkn1} bkn2:{bkn2}")
                    if ((self.start_time.multiframe + self.start_time.timeslot) % 4) != 1 and not self.forced:
                        raise ValueError(
                            f"For {type(self).__name__}, (MN+TN)%4 != 1 for TP bkn1:{bkn1} bkn2:{bkn2} "
                            f"(MN={self.start_time.multiframe}, TN={self.start_time.timeslot})")
                elif self.phy_channel_type == PhysicalChannelType.CONTROL_CHANNEL:
                    if not 1 <= self.start_time.frame <= MULTIFRAME_TDMAFRAME_LENGTH and not self.forced:
                        raise ValueError(f"For {type(self).__name__}, FN {self.start_time.frame}"
                                         f" invalid for CP bkn1:{bkn1} bkn2:{bkn2}")
                    if self.start_time.frame == CONTROL_FRAME_NUMBER:
                        if ((self.start_time.multiframe + self.start_time.timeslot) % 4) != 1 and not self.forced:
                            raise ValueError(
                                f"For {type(self).__name__}, (MN+TN)%4 != 1 for CP control frame "
                                f"(MN={self.start_time.multiframe}, TN={self.start_time.timeslot})")
                else:
                    raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                                     f" invalid for bkn1:{bkn1} bkn2:{bkn2}")
                return (burst_type, mixed)

            case (ChannelName.SCH_HD_CHANNEL, ChannelName.BLCH_CHANNEL):
                # SCH/HD in BKN1, and BKN2 is SCH/HD (or BLCH replacing it):
                # - on TP: FN == control frame
                # - on CP or UP: FN:[1..18]
                if self.phy_channel_type == PhysicalChannelType.TRAFFIC_CHANNEL:
                    if self.start_time.frame != CONTROL_FRAME_NUMBER and not self.forced:
                        raise ValueError(f"For {type(self).__name__}, FN {self.start_time.frame}"
                                         f" invalid for TP bkn1:{bkn1} bkn2:{bkn2}")
                elif self.phy_channel_type in (PhysicalChannelType.CONTROL_CHANNEL, PhysicalChannelType.UNASGN_CHANNEL):
                    if not 1 <= self.start_time.frame <= MULTIFRAME_TDMAFRAME_LENGTH and not self.forced:
                        raise ValueError(
                            f"For {type(self).__name__}, FN {self.start_time.frame} "
                            f"invalid for phy {self.phy_channel_type} bkn1:{bkn1} bkn2:{bkn2}")
                else:
                    raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                                     f" invalid for bkn1:{bkn1} bkn2:{bkn2}")
                return (burst_type, mixed)
            case (ChannelName.SCH_HD_CHANNEL, _):
                if bkn2 != ChannelName.SCH_HD_CHANNEL:
                    raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                                     f" invalid for bkn1:{bkn1} bkn2:{bkn2}")
                # SCH/HD in BKN1, and BKN2 is SCH/HD (or BLCH replacing it):
                # - on TP: FN == control frame
                # - on CP or UP: FN:[1..18]
                if self.phy_channel_type == PhysicalChannelType.TRAFFIC_CHANNEL:
                    if self.start_time.frame != CONTROL_FRAME_NUMBER and not self.forced:
                        raise ValueError(f"For {type(self).__name__}, FN {self.start_time.frame}"
                                         f" invalid for TP bkn1:{bkn1} bkn2:{bkn2}")
                elif self.phy_channel_type in (PhysicalChannelType.CONTROL_CHANNEL, PhysicalChannelType.UNASGN_CHANNEL):
                    if not 1 <= self.start_time.frame <= MULTIFRAME_TDMAFRAME_LENGTH and not self.forced:
                        raise ValueError(
                            f"For {type(self).__name__}, FN {self.start_time.frame}"
                            f"invalid for phy {self.phy_channel_type} bkn1:{bkn1} bkn2:{bkn2}")
                else:
                    raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                                     f" invalid for bkn1:{bkn1} bkn2:{bkn2}")
                return (burst_type, mixed)
            case _:
                raise ValueError(f"For {type(self).__name__}, invalid combination bkn1:{bkn1} bkn2:{bkn2}")

###################################################################################################


class SyncContDownlinkBurst(SynchronousDownlinkMixin, Burst):
    __slots__ = ()
    sn_max = 255*2
    start_guard_bit_period = 12
    end_guard_bit_period = 10
    subslot_width = 2
    link_direction = LinkDirection.DOWNLINK

    ALLOWED_PHY = {PhysicalChannelType.CONTROL_CHANNEL, PhysicalChannelType.TRAFFIC_CHANNEL,
                   PhysicalChannelType.UNASGN_CHANNEL}
    DEFAULT_PHY = PhysicalChannelType.CONTROL_CHANNEL
    CONTINUITY_MODE = BurstContinuity.REQUIRED
    CONTINUITY_COMPATIBLE_BURST_TYPES = {VDBurstTypes.CONT_NORMAL_DOWNLINK_BURST,
                                         VDBurstTypes.CONT_SYNCH_DOWNLINK_BURST}
    CONTINUITY_BURST_TYPE = VDBurstTypes.CONT_SYNCH_DOWNLINK_BURST

    phy_channel_type: PhysicalChannelType

    def construct_burst_sequence(self, input_logical_ch_sb: BSCH | SCH_HD | LogicalChannelVD,
                                 input_logical_ch_bbk: AACH | LogicalChannelVD,
                                 input_logical_ch_bkn2: BNCH | BLCH | SCH_HD | LogicalChannelVD,
                                 ramp_up_down_state: tuple[bool, bool] = (False, False)) -> NDArray[uint8]:
        if input_logical_ch_bbk.channel != ChannelName.AACH_CHANNEL:
            raise ValueError(f"Passed broadcast block is invalid for {type(self).__name__} expected"
                             f" {ChannelName.AACH_CHANNEL}")
        self.burst_type = BurstContent.BURST_CONTROL_TYPE
        bkn1 = input_logical_ch_sb.channel
        bkn2 = input_logical_ch_bkn2.channel
        _, multiple_logical_ch_state = self._validate_normal_downlink_mapping(bkn1, bkn2)
        self.mixed_burst = multiple_logical_ch_state

        # Build the burst
        burst_bit_seq = empty(shape=(self.sn_max), dtype=uint8)

        if ramp_up_down_state[0]:
            # if we are ramp up (TRUE), it means that this is the first burst
            burst_bit_seq[:12] = zeros(shape=self.start_guard_bit_period, dtype=uint8)
            self.start_ramp_period = self.end_guard_bit_period
        else:
            # other we are continuous (or we are ramping down add preceding bits per 9.4.5.1 - Table 28)
            burst_bit_seq[:12] = NORMAL_TRAINING_SEQUENCE[2][10:22]
            self.start_ramp_period = 0

        # temporarily skip phase adjustment bits C - [12:14]
        burst_bit_seq[14:94] = FREQUENCY_CORRECTION_FIELD
        burst_bit_seq[94:214] = input_logical_ch_sb.type_5_blocks[0][:120]
        burst_bit_seq[214:252] = SYNCHRONIZATION_TRAINING_SEQUENCE
        burst_bit_seq[252:282] = input_logical_ch_bbk.type_5_blocks[0]
        burst_bit_seq[282:498] = input_logical_ch_bkn2.type_5_blocks[0][:216]   # type: ignore[attr-defined]
        # temporarily skip phase adjustment bits D - [498:500]
        if ramp_up_down_state[1]:
            # if we are ramp down (TRUE), it means that this is the last burst we are ramping down
            burst_bit_seq[500:510] = zeros(shape=self.end_guard_bit_period, dtype=uint8)
            self.end_ramp_period = self.end_guard_bit_period
        else:
            # otherwise we are continuous (or we are have ramped up add preceding bits per 9.4.5.1 - Table 27)
            burst_bit_seq[500:510] = NORMAL_TRAINING_SEQUENCE[2][0:10]
            self.end_ramp_period = 0

        # Now insert phase adjustment bits
        burst_bit_seq[12:14] = calculate_phase_adjustment_bits(burst_bit_seq, PHASE_ADJUSTMENT_SYMBOL_RANGE['c'], 0)
        burst_bit_seq[498:500] = calculate_phase_adjustment_bits(burst_bit_seq, PHASE_ADJUSTMENT_SYMBOL_RANGE['d'], 0)
        return burst_bit_seq

    def deconstuct_burst_sequence(self) -> None:
        raise NotImplementedError

###################################################################################################


class SyncDiscontDownlinkBurst(SynchronousDownlinkMixin, Burst):
    __slots__ = ()
    sn_max = 246*2
    start_guard_bit_period = 10
    end_guard_bit_period = 8
    subslot_width = 2
    link_direction = LinkDirection.DOWNLINK

    ALLOWED_PHY = {PhysicalChannelType.CONTROL_CHANNEL, PhysicalChannelType.TRAFFIC_CHANNEL,
                   PhysicalChannelType.UNASGN_CHANNEL}
    DEFAULT_PHY = PhysicalChannelType.CONTROL_CHANNEL
    CONTINUITY_MODE = BurstContinuity.OPTIONAL
    CONTINUITY_COMPATIBLE_BURST_TYPES = {VDBurstTypes.DISCONT_NORMAL_DOWNLINK_BURST,
                                         VDBurstTypes.DISCONT_SYNCH_DOWNLINK_BURST}
    CONTINUITY_BURST_TYPE = VDBurstTypes.DISCONT_SYNCH_DOWNLINK_BURST

    phy_channel_type: PhysicalChannelType

    def construct_burst_sequence(self, input_logical_ch_sb: BSCH | SCH_HD | LogicalChannelVD,
                                 input_logical_ch_bbk: AACH | LogicalChannelVD,
                                 input_logical_ch_bkn2: BNCH | BLCH | SCH_HD | LogicalChannelVD,
                                 ramp_up_down_state: tuple[bool, bool] = (True, True)) -> NDArray[uint8]:
        if input_logical_ch_bbk.channel != ChannelName.AACH_CHANNEL:
            raise ValueError(f"Passed broadcast block is invalid for {type(self).__name__} expected"
                             f" {ChannelName.AACH_CHANNEL}")
        self.burst_type = BurstContent.BURST_CONTROL_TYPE
        bkn1 = input_logical_ch_sb.channel
        bkn2 = input_logical_ch_bkn2.channel

        _, multiple_logical_ch_state = self._validate_normal_downlink_mapping(bkn1, bkn2)
        self.mixed_burst = multiple_logical_ch_state

        # Build the burst
        d = self.start_guard_bit_period
        burst_bit_seq = empty(shape=(self.sn_max)+d+self.end_guard_bit_period, dtype=uint8)

        burst_bit_seq[d:2+d] = NORMAL_TRAINING_SEQUENCE[2][20:22]
        # temporarily skip phase adjustment bits i - [d+2:4+d]
        burst_bit_seq[d+4:84+d] = FREQUENCY_CORRECTION_FIELD
        burst_bit_seq[d+84:204+d] = input_logical_ch_sb.type_5_blocks[0][:120]
        burst_bit_seq[d+204:242+d] = SYNCHRONIZATION_TRAINING_SEQUENCE
        burst_bit_seq[d+242:272+d] = input_logical_ch_bbk.type_5_blocks[0][:30]
        burst_bit_seq[d+272:488+d] = input_logical_ch_bkn2.type_5_blocks[0][:216]
        # temporarily skip phase adjustment bits j - [d+488:490+d]
        burst_bit_seq[d+490:492+d] = NORMAL_TRAINING_SEQUENCE[2][:2]

        # Now insert phase adjustment bits
        burst_bit_seq[d+2:4+d] = calculate_phase_adjustment_bits(burst_bit_seq,
                                                                 PHASE_ADJUSTMENT_SYMBOL_RANGE['i'], d)
        burst_bit_seq[d+488:490+d] = calculate_phase_adjustment_bits(burst_bit_seq,
                                                                     PHASE_ADJUSTMENT_SYMBOL_RANGE['j'], d)
        # must add guard period training sequence if there is no ramping at the start
        if ramp_up_down_state[0]:
            burst_bit_seq[:d] = zeros(shape=self.start_guard_bit_period, dtype=uint8)
            self.start_ramp_period = d
        else:
            # add preceding bits per 9.4.5.2
            burst_bit_seq[:d] = NORMAL_TRAINING_SEQUENCE[2][10:20]
            self.start_ramp_period = 0
        # must add guard period training sequence if there is no ramping at the end
        if ramp_up_down_state[1]:
            burst_bit_seq[492+d:510] = zeros(shape=self.end_guard_bit_period, dtype=uint8)
            self.end_ramp_period = TIMESLOT_BIT_LENGTH - (492+d)
        else:
            # add following bits per 9.4.5.2
            burst_bit_seq[492+d:510] = NORMAL_TRAINING_SEQUENCE[2][2:10]
            self.end_ramp_period = 0
        return burst_bit_seq

    def deconstuct_burst_sequence(self) -> None:
        raise NotImplementedError

###################################################################################################


class LinearizationUplinkBurst(Burst):
    __slots__ = ()
    sn_max = 120*2
    start_guard_bit_period = 34    # not in the standard just chosen
    end_guard_bit_period = 15
    subslot_width = 1
    link_direction = LinkDirection.UPLINK

    ALLOWED_PHY = {PhysicalChannelType.CONTROL_CHANNEL, PhysicalChannelType.TRAFFIC_CHANNEL,
                   PhysicalChannelType.UNASGN_CHANNEL}
    DEFAULT_PHY = PhysicalChannelType.TRAFFIC_CHANNEL
    CONTINUITY_MODE = BurstContinuity.ISOLATED
    CONTINUITY_COMPATIBLE_BURST_TYPES = set()
    CONTINUITY_BURST_TYPE = VDBurstTypes.LINEARIZATION_BURST

    def construct_burst_sequence(self, input_logical_ch_ssn1: CLCH | LogicalChannelVD,
                                 ramp_up_down_state: tuple[bool, bool] = (True, True)) -> NDArray[uint8]:
        self.burst_type = BurstContent.BURST_LINEARIZATION_TYPE
        if self.phy_channel_type in (PhysicalChannelType.TRAFFIC_CHANNEL, PhysicalChannelType.CONTROL_CHANNEL):
            if self.start_time.frame != CONTROL_FRAME_NUMBER and not self.forced:
                raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                                 f", FN {self.start_time.frame} invalid for ssn{self.start_time.subslot}"
                                 f": {input_logical_ch_ssn1.channel}")
            if (self.start_time.multiframe + self.start_time.timeslot) % 4 != 3 and not self.forced:
                raise ValueError(f"For {type(self).__name__}, (MN+TN)%4 != 3 for CP control frame "
                                 f"(MN={self.start_time.multiframe}, TN={self.start_time.timeslot})")  # per 9.5.2 (74)
        if self.start_time.subslot != 1 and not self.forced:
            raise ValueError(f" For {type(self).__name__}, subslot {self.start_time.subslot} is invalid, expected (1)")

        if input_logical_ch_ssn1.channel != ChannelName.CLCH_CHANNEL:
            raise ValueError(f"For {type(self).__name__}, phy {self.phy_channel_type}"
                             f", invalid ssn of {input_logical_ch_ssn1.channel}")

        # Build the burst
        d = self.start_guard_bit_period
        burst_bit_seq = empty(shape=(self.sn_max)+d+self.end_guard_bit_period, dtype=uint8)
        burst_bit_seq[0:d] = zeros(shape=self.start_guard_bit_period, dtype=uint8)
        burst_bit_seq[d:206+d] = input_logical_ch_ssn1.type_5_blocks[0][:206]
        # End guard bits
        burst_bit_seq[d+206:255] = zeros(shape=self.end_guard_bit_period, dtype=uint8)
        self.start_ramp_period = self.start_guard_bit_period
        self.end_ramp_period = self.end_guard_bit_period
        return burst_bit_seq

    def deconstuct_burst_sequence(self) -> None:
        raise NotImplementedError

###################################################################################################


class SimulationNonActiveTxBurst(Burst):
    __slots__ = ()
    sn_max = 510
    start_guard_bit_period = 0
    end_guard_bit_period = 0
    subslot_width = 2

    ALLOWED_PHY = {PhysicalChannelType.CONTROL_CHANNEL, PhysicalChannelType.TRAFFIC_CHANNEL,
                   PhysicalChannelType.UNASGN_CHANNEL}
    DEFAULT_PHY = PhysicalChannelType.TRAFFIC_CHANNEL
    CONTINUITY_MODE = BurstContinuity.ISOLATED
    CONTINUITY_COMPATIBLE_BURST_TYPES = set()
    CONTINUITY_BURST_TYPE = VDBurstTypes.SIMULATION_NULL_BURST

    def __init__(self, phy_channel: PhysicalChannel, tetra_time: TDMATime | None = None, forced: bool = False, *,
                 link_direction: LinkDirection = LinkDirection.DOWNLINK):
        self.link_direction = link_direction
        super().__init__(phy_channel, tetra_time, forced)

    def construct_burst_sequence(self) -> None:
        return None

    def deconstuct_burst_sequence(self) -> None:
        raise NotImplementedError


class SimulationNonActiveTxSubslotBurst(Burst):
    __slots__ = ()
    sn_max = 255
    start_guard_bit_period = 0
    end_guard_bit_period = 0
    subslot_width = 1

    ALLOWED_PHY = {PhysicalChannelType.CONTROL_CHANNEL, PhysicalChannelType.TRAFFIC_CHANNEL,
                   PhysicalChannelType.UNASGN_CHANNEL}
    DEFAULT_PHY = PhysicalChannelType.TRAFFIC_CHANNEL
    CONTINUITY_MODE = BurstContinuity.ISOLATED
    CONTINUITY_COMPATIBLE_BURST_TYPES = set()
    CONTINUITY_BURST_TYPE = VDBurstTypes.SIMULATION_NULL_BURST

    def __init__(self, phy_channel: PhysicalChannel, tetra_time: TDMATime | None = None, forced: bool = False, *,
                 link_direction: LinkDirection = LinkDirection.UPLINK):
        self.link_direction = link_direction
        super().__init__(phy_channel, tetra_time, forced)

    def construct_burst_sequence(self) -> None:
        return None

    def deconstuct_burst_sequence(self) -> None:
        raise NotImplementedError
