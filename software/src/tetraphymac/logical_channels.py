"""
logical_channels.py contains the logical channels as described in EN 300 392-2 V2.4.2. Logical channels are the basis
for bursts and exist at the upper PHY layer, their purpose is to take in control plane or traffic plane data from the
MAC and perform the appropriate CRC, interleaving, encoding, and interleaving on data before the resultant type 5 blocks
are used in phyiscal channel bursts as uplink/downlink control, traffic, broadcast, or linearization blocks/subslots
"""
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal, ClassVar, Self
from numpy.random import SeedSequence, Generator, PCG64, randint
from numpy import uint8, array, empty

from numpy.typing import NDArray

from .constants import SlotLength, ChannelKind, ChannelName
from .coding_scrambling import crc16_decoder, crc16_encoder, rcpc_decoder, rcpc_encoder, \
    rm3014_decoder, rm3014_encoder, block_deinterleaver, descrambler, n_block_interleaver, block_interleaver, \
    n_block_deinterleaver, scrambler

# Per EN 300 392-2 V2.4.2 - 8.3
LOGICAL_CH_TAIL_BITS = array([0, 0, 0, 0], uint8)  # The zero-valued tail bits appended to type-1 bits
EMPTY_UINT8 = empty((0, 0), dtype=uint8)


@dataclass(slots=True, init=False)
class LogicalChannelVD(ABC):
    '''
    logical channels contain:
        1. a method to construct type-5 bits in type 5 blocks
        from type-1 information bits in type-1 blocks from MAC

        2. a method to construct type-1 bits in type 1 blocks from
        type-5 recieved bits in type-5 blocks from PHY
    '''

    # attributes contain the various types of bits, all are stored for now for analysis when needed
    type_5_blocks: NDArray[uint8]
    type_4_blocks: NDArray[uint8]
    type_3_blocks: NDArray[uint8]
    type_2_blocks: NDArray[uint8]
    type_1_blocks: NDArray[uint8]

    channel: ClassVar[ChannelName]      # Describes the written name of the logical channel
    channel_type: ClassVar[ChannelKind]  # Channel type either traffic or control
    m: int
    n: int
    k1: int            # Number of input bits per block
    k5: int            # Number of output bits per block

    crc_result: int

    seed_seq: SeedSequence
    rng_gen: Generator

    @property
    def has_type_5_blocks(self) -> bool:
        """
        Returns True if the logical channels has `type_5_blocks` that are filled, else False
        """
        return not self.type_5_blocks.size == 0

    @property
    def has_type_1_blocks(self) -> bool:
        """
        Returns True if the logical channels has `type_1_blocks` that are filled, else False
        """
        return not self.type_1_blocks.size == 0

    def __init__(self, seed_seq: SeedSequence | None = None) -> None:
        self.type_1_blocks = EMPTY_UINT8
        self.type_2_blocks = EMPTY_UINT8
        self.type_3_blocks = EMPTY_UINT8
        self.type_4_blocks = EMPTY_UINT8
        self.type_5_blocks = EMPTY_UINT8

        self.m = 0
        self.crc_result = 0
        if seed_seq is None:
            self.seed_seq = SeedSequence()
        else:
            self.seed_seq = seed_seq.spawn(1)[0]
        self.rng_gen = Generator(PCG64(self.seed_seq))

    def get_type_5_block_view(self, i: int) -> Self:
        """
        Returns the instance but with a view of the `type_5_blocks` that only shows the block index of `i`
        meaning if a caller says `type_5_blocks[0]` it will actually return `type_5_blocks[i]` of the original non-view
        return instance.

        This is used in burst sequence generation since burst's do not alter logical channel data but
        only can construct 1 burst at time using the [0]'th block of the 'type_5_blocks` of a logical channel, and in
        some cases (traffic channels only) `type_5_block` has more than 1 block of burst data because of interleaving,
        therefore creating a usecase for generating a view into a specific block of data that will not be altered.

        :param i: The logical channel block index to generate a view copy for
        :type i: int
        :return: Returns a the instance but with a view of having only 1 block of type 5 data specified by i
        :rtype: Self
        """
        view = type(self)(seed_seq=self.seed_seq)
        view.m = 1
        view.type_5_blocks = self.type_5_blocks[i:i+1]

        return view

    def generate_rnd_input(self, m: int = 1) -> NDArray[uint8]:
        """
        Generates m-blocks of `k1` number of type-1 bits that are random 0's and 1's stored in a uint8 numpy array

        :param self: Logical channel child implementation
        :param m: Number of blocks, default is 1
        :type m: int
        :return: `k1` (depedant on specific logical ch) number of numpy random 0's and 1's
         stored in uint8 numpy array
        :rtype: NDArray[uint8]
        """
        return randint(0, 2, size=(m, self.k1), dtype=uint8)

    def validate_k_length(self, k: Literal[1] | Literal[5]):
        """
        Validates the number of bits in the k_ type blocks of the logical channel for k=1 or 5

        :param self: Logical channel child implementation
        :param k: either verifiy `type_1_blocks` for k=1, or `type_5_blocks` for k=5
        :type k: Literal[1] | Literal[5]
        """

        if self.m == 0:
            raise ValueError("m unspecified")
        if k == 5:
            if self.k5 == 0:
                raise ValueError("k5 unspecified")
            if self.type_5_blocks.size == 0:
                raise RuntimeError("type_5_blocks unspecified")
            if self.type_5_blocks.shape[1] != self.k5:
                raise RuntimeError(f"For logical channel {self.__class__.__name__}"
                                   f", expected k5: {self.k5} output bits, recieved {self.type_5_blocks.shape}")
        elif k == 1:
            if self.k1 == 0:
                raise ValueError("k1 unspecified")
            if self.type_1_blocks.size == 0:
                raise RuntimeError("type_1_blocks unspecified")
            if self.type_1_blocks.shape[1] != self.k1:
                raise RuntimeError(f"For logical channel {self.__class__.__name__}"
                                   f", expected k1: {self.k1} output bits, recieved {self.type_1_blocks.shape}")

    @abstractmethod
    def encode_type5_bits(self, input_data_blocks: NDArray[uint8]) -> None:
        """
        Base abstract method that converts PDU bit data into logical channel blocks
        """
        raise NotImplementedError

    @abstractmethod
    def decode_type5_bits(self, input_data_blocks: NDArray[uint8]) -> None:
        """
        Base abstract method that converts logical channel blocks into PDU data
        """
        raise NotImplementedError

    def __str__(self) -> str:
        return f"{self.channel.value}"

    def __deepcopy__(self, memo: dict) -> Self:  # type: ignore

        new_channel = type(self).__new__(type(self))
        # https://zetcode.com/python/dunder-deepcopy/, for memo usage for recusive copying
        # need to set it before refering to current object attributes below
        memo[id(self)] = new_channel

        # Copy the numpy bit arrays
        new_channel.type_1_blocks = deepcopy(self.type_1_blocks, memo)  # type: ignore
        new_channel.type_2_blocks = deepcopy(self.type_2_blocks, memo)  # type: ignore
        new_channel.type_3_blocks = deepcopy(self.type_3_blocks, memo)  # type: ignore
        new_channel.type_4_blocks = deepcopy(self.type_4_blocks, memo)  # type: ignore
        new_channel.type_5_blocks = deepcopy(self.type_5_blocks, memo)  # type: ignore

        # Copy common runtime attributes and the crc result
        new_channel.m = self.m
        new_channel.crc_result = self.crc_result

        # Traffic channels have a dynamically assigned interleaving depth
        if isinstance(self, TrafficChannel):
            new_channel.n = self.n

        # Speech traffic ch's have dynamically assigned block sizes k1, k5 based on if they have stolen subslots
        if isinstance(self, TCH_S):
            new_channel.slot_length = self.slot_length  # type: ignore
            new_channel.k1 = self.k1
            new_channel.k5 = self.k5

        # Copy the rng states (if we had re-init instead these would change)
        new_channel.seed_seq = deepcopy(self.seed_seq, memo)  # type: ignore
        new_channel.rng_gen = deepcopy(self.rng_gen, memo)  # type: ignore

        return new_channel

###################################################################################################


# Control CHannels (CCH)
class ControlChannel(LogicalChannelVD):
    '''
    Parent wrapping class for the various child control channel classes. Used to allow for easy grouping of child
    classes in burst building.
    '''
    __slots__ = ()
    channel_type = ChannelKind.CONTROL_TYPE

###################################################################################################


class BCCH(ControlChannel):
    '''
    Broadcast Control CHannel (BCCH)

    The BCCH shall be a uni-directional channel for common use by all MSs.
    It shall broadcast general information to all MSs
    '''
    __slots__ = ()

    def __init__(self, seed_seq: SeedSequence | None = None) -> None:  # pylint: disable=useless-parent-delegation
        super().__init__(seed_seq)


class BNCH(BCCH):
    '''
    Broadcast Network CHannel (BNCH)

    down-link only, broadcasts network information to MSs.
    '''
    __slots__ = ()

    k1 = 124
    k5 = 216
    n = 1
    channel = ChannelName.BNCH_CHANNEL

    def encode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Performs encoding of 1 block of type-1 bits in input_data_blocks into 1 block within self.type_5_blocks

        :param self: BNCH logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 124, but with only 1 block/row
         to be encoded into self.type_5_blocks of length 216
        :type input_data_blocks: NDArray[uint8]
        """
        self.m = input_data_blocks.shape[0]
        if self.m != 1:
            raise ValueError(f"For type logical channel: {self.__class__.__name__}"
                             f", only 1 data block is supported but {self.m} was passed")
        self.type_1_blocks = input_data_blocks
        self.validate_k_length(1)

        self.type_2_blocks = empty(shape=(self.m, 144), dtype=uint8)
        self.type_2_blocks[0][:-4] = crc16_encoder(self.type_1_blocks[0])
        self.type_2_blocks[0][-4:] = LOGICAL_CH_TAIL_BITS

        self.type_3_blocks = empty(shape=(self.m, 216), dtype=uint8)
        self.type_3_blocks[0] = rcpc_encoder(self.type_2_blocks[0], 2, 3)

        self.type_4_blocks = empty(shape=(self.m, 216), dtype=uint8)
        self.type_4_blocks[0] = block_interleaver(self.type_3_blocks[0], 101)

        self.type_5_blocks = empty(shape=(self.m, 216), dtype=uint8)
        self.type_5_blocks[0] = scrambler(self.type_4_blocks[0])
        self.validate_k_length(5)

    def decode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Performs decoding of 1 block of type-5 bits in input_data_blocks into 1 block within self.type_1_blocks

        :param self: BNCH logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 216, but with only 1 block/row
         to be decoded into self.type_1_blocks of length 124
        :type input_data_blocks: NDArray[uint8]
        """
        self.m = input_data_blocks.shape[0]
        if self.m != 1:
            raise ValueError(f"For type logical channel: {self.__class__.__name__}"
                             f", only 1 data block is supported but {self.m} was passed")
        self.type_5_blocks = input_data_blocks
        self.validate_k_length(5)
        self.type_4_blocks = empty(shape=(self.m, 216), dtype=uint8)
        self.type_4_blocks[0] = descrambler(self.type_5_blocks[0])

        self.type_3_blocks = empty(shape=(self.m, 216), dtype=uint8)
        self.type_3_blocks[0] = block_deinterleaver(self.type_4_blocks[0], 101)

        self.type_2_blocks = empty(shape=(self.m, 144), dtype=uint8)
        self.type_2_blocks[0] = rcpc_decoder(self.type_3_blocks[0], 144, 2, 3)

        self.type_1_blocks = empty(shape=(self.m, 124), dtype=uint8)
        self.type_1_blocks[0], self.crc_result = crc16_decoder(self.type_2_blocks[0][:-4])
        self.validate_k_length(1)


class BSCH(BCCH):
    '''
    Broadcast Synchronization Channel (BNCH)

    down-link only, broadcast information used for time and scrambling synchronization of the MSs
    '''
    __slots__ = ()
    k1 = 60
    k5 = 120
    n = 1
    channel = ChannelName.BSCH_CHANNEL

    def encode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Performs encoding of 1 block of type-1 bits in input_data_blocks into 1 block within self.type_5_blocks

        :param self: BSCH logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 60, but with only 1 block/row
         to be encoded into self.type_5_blocks of length 120
        :type input_data_blocks: NDArray[uint8]
        """
        self.m = input_data_blocks.shape[0]
        if self.m != 1:
            raise ValueError(f"For type logical channel: {self.__class__.__name__}"
                             f", only 1 data block is supported but {self.m} was passed")

        self.type_1_blocks = input_data_blocks
        self.validate_k_length(1)

        self.type_2_blocks = empty(shape=(self.m, 80), dtype=uint8)
        self.type_2_blocks[0][:-4] = crc16_encoder(input_data_blocks[0])
        self.type_2_blocks[0][-4:] = LOGICAL_CH_TAIL_BITS

        self.type_3_blocks = empty(shape=(self.m, 120), dtype=uint8)
        self.type_3_blocks[0] = rcpc_encoder(self.type_2_blocks[0], 2, 3)

        self.type_4_blocks = empty(shape=(self.m, 120), dtype=uint8)
        self.type_4_blocks[0] = block_interleaver(self.type_3_blocks[0], 11)

        self.type_5_blocks = empty(shape=(self.m, 120), dtype=uint8)
        self.type_5_blocks[0] = scrambler(self.type_4_blocks[0], bsch_state=True)
        self.validate_k_length(5)

    def decode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Performs decoding of 1 block of type-5 bits in input_data_blocks into 1 block within self.type_1_blocks

        :param self: BSCH logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 120, but with only 1 block/row
         to be decoded into self.type_1_blocks of length 60
        :type input_data_blocks: NDArray[uint8]
        """
        self.m = input_data_blocks.shape[0]
        if self.m != 1:
            raise ValueError(f"For type logical channel: {self.__class__.__name__}"
                             f", only 1 data block is supported but {self.m} was passed")
        self.type_5_blocks = input_data_blocks
        self.validate_k_length(5)

        self.type_4_blocks = empty(shape=(self.m, 120), dtype=uint8)
        self.type_4_blocks[0] = descrambler(self.type_5_blocks[0], bsch_state=True)

        self.type_3_blocks = empty(shape=(self.m, 120), dtype=uint8)
        self.type_3_blocks[0] = block_deinterleaver(self.type_4_blocks[0], 11)

        self.type_2_blocks = empty(shape=(self.m, 80), dtype=uint8)
        self.type_2_blocks[0] = rcpc_decoder(self.type_3_blocks[0], 80, 2, 3)

        self.type_1_blocks = empty(shape=(self.m, 60), dtype=uint8)
        self.type_1_blocks[0], self.crc_result = crc16_decoder(self.type_2_blocks[0][:-4])
        self.validate_k_length(1)

###################################################################################################

###################################################################################################


# note linearization channels are not included here since they really only need to be considered at burst level
class SCH(ControlChannel):
    '''
    Signalling CHannel (SCH)

    The SCH shall be shared by all MSs, but may carry messages specific to one or one group of MSs. System operation
    requires the establishment of at least one SCH per BS. SCH may be divided into 3 categories,
    depending on the size of the message:
    '''
    __slots__ = ()


class SCH_F(SCH):  # pylint: disable=invalid-name
    '''
    Full size Signalling Channel (SCH/F)

    bidirectional channel used for full size messages.
    '''
    __slots__ = ()
    k1 = 268
    k5 = 432
    n = 1
    channel = ChannelName.SCH_F_CHANNEL

    def encode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Performs encoding of 1 block of type-1 bits in input_data_blocks into 1 block within self.type_5_blocks

        :param self: SCH_F logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 268, but with only 1 block/row
         to be encoded into self.type_5_blocks of length 432
        :type input_data_blocks: NDArray[uint8]
        """
        self.m = input_data_blocks.shape[0]
        if self.m != 1:
            raise ValueError(f"For type logical channel: {self.__class__.__name__}"
                             f", only 1 data block is supported but {self.m} was passed")
        self.type_1_blocks = input_data_blocks
        self.validate_k_length(1)

        self.type_2_blocks = empty(shape=(self.m, 288), dtype=uint8)
        self.type_2_blocks[0][:-4] = crc16_encoder(self.type_1_blocks[0])
        self.type_2_blocks[0][-4:] = LOGICAL_CH_TAIL_BITS

        self.type_3_blocks = empty(shape=(self.m, 432), dtype=uint8)
        self.type_3_blocks[0] = rcpc_encoder(self.type_2_blocks[0], 2, 3)

        self.type_4_blocks = empty(shape=(self.m, 432), dtype=uint8)
        self.type_4_blocks[0] = block_interleaver(self.type_3_blocks[0], 103)

        self.type_5_blocks = empty(shape=(self.m, 432), dtype=uint8)
        self.type_5_blocks[0] = scrambler(self.type_4_blocks[0])
        self.validate_k_length(5)

    def decode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Performs decoding of 1 block of type-5 bits in input_data_blocks into 1 block within self.type_1_blocks

        :param self: SCH_F logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 432, but with only 1 block/row
         to be decoded into self.type_1_blocks of length 268
        :type input_data_blocks: NDArray[uint8]
        """
        self.m = input_data_blocks.shape[0]
        if self.m != 1:
            raise ValueError(f"For type logical channel: {self.__class__.__name__}"
                             f", only 1 data block is supported but {self.m} was passed")
        self.type_5_blocks = input_data_blocks
        self.validate_k_length(5)

        self.type_4_blocks = empty(shape=(self.m, 432), dtype=uint8)
        self.type_4_blocks[0] = descrambler(self.type_5_blocks[0])

        self.type_3_blocks = empty(shape=(self.m, 432), dtype=uint8)
        self.type_3_blocks[0] = block_deinterleaver(self.type_4_blocks[0], 103)

        self.type_2_blocks = empty(shape=(self.m, 288), dtype=uint8)
        self.type_2_blocks[0] = rcpc_decoder(self.type_3_blocks[0], 288, 2, 3)

        self.type_1_blocks = empty(shape=(self.m, 268), dtype=uint8)
        self.type_1_blocks[0], self.crc_result = crc16_decoder(self.type_2_blocks[0][:-4])
        self.validate_k_length(1)


class SCH_HD(SCH):  # pylint: disable=invalid-name
    '''
    Half size Downlink Signalling Channel (SCH/HD)

    downlink only, used for half size messages.
    '''
    __slots__ = ()
    k1 = 124
    k5 = 216
    n = 1
    channel = ChannelName.SCH_HD_CHANNEL

    def encode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Performs encoding of 1 block of type-1 bits in input_data_blocks into 1 block within self.type_5_blocks

        :param self: SCH_HD logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 124, but with only 1 block/row
         to be encoded into self.type_5_blocks of length 216
        :type input_data_blocks: NDArray[uint8]
        """
        self.m = input_data_blocks.shape[0]
        if self.m != 1:
            raise ValueError(f"For type logical channel: {self.__class__.__name__}"
                             f", only 1 data block is supported but {self.m} was passed")
        self.type_1_blocks = input_data_blocks
        self.validate_k_length(1)

        self.type_2_blocks = empty(shape=(self.m, 144), dtype=uint8)
        self.type_2_blocks[0][:-4] = crc16_encoder(self.type_1_blocks[0])
        self.type_2_blocks[0][-4:] = LOGICAL_CH_TAIL_BITS

        self.type_3_blocks = empty(shape=(self.m, 216), dtype=uint8)
        self.type_3_blocks[0] = rcpc_encoder(self.type_2_blocks[0], 2, 3)

        self.type_4_blocks = empty(shape=(self.m, 216), dtype=uint8)
        self.type_4_blocks[0] = block_interleaver(self.type_3_blocks[0], 101)

        self.type_5_blocks = empty(shape=(self.m, 216), dtype=uint8)
        self.type_5_blocks[0] = scrambler(self.type_4_blocks[0])
        self.validate_k_length(5)

    def decode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Performs decoding of 1 block of type-5 bits in input_data_blocks into 1 block within self.type_1_blocks

        :param self: SCH_HD logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 216, but with only 1 block/row
         to be decoded into self.type_1_blocks of length 124
        :type input_data_blocks: NDArray[uint8]
        """
        self.m = input_data_blocks.shape[0]
        if self.m != 1:
            raise ValueError(f"For type logical channel: {self.__class__.__name__}"
                             f", only 1 data block is supported but {self.m} was passed")
        self.type_5_blocks = input_data_blocks
        self.validate_k_length(5)
        self.type_4_blocks = empty(shape=(self.m, 216), dtype=uint8)
        self.type_4_blocks[0] = descrambler(self.type_5_blocks[0])

        self.type_3_blocks = empty(shape=(self.m, 216), dtype=uint8)
        self.type_3_blocks[0] = block_deinterleaver(self.type_4_blocks[0], 101)

        self.type_2_blocks = empty(shape=(self.m, 144), dtype=uint8)
        self.type_2_blocks[0] = rcpc_decoder(self.type_3_blocks[0], 144, 2, 3)

        self.type_1_blocks = empty(shape=(self.m, 124), dtype=uint8)
        self.type_1_blocks[0], self.crc_result = crc16_decoder(self.type_2_blocks[0][:-4])
        self.validate_k_length(1)


class SCH_HU(SCH):  # pylint: disable=invalid-name
    '''
    Half size Uplink Signalling Channel (SCH/HU)

    uplink only, used for half size messages.
    '''
    __slots__ = ()
    k1 = 92
    k5 = 168
    n = 1
    channel = ChannelName.SCH_HU_CHANNEL

    def encode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Performs encoding of 1 block of type-1 bits in input_data_blocks into 1 block within self.type_5_blocks

        :param self: SCH_HU logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 92, but with only 1 block/row
         to be encoded into self.type_5_blocks of length 168
        :type input_data_blocks: NDArray[uint8]
        """
        self.m = input_data_blocks.shape[0]
        if self.m != 1:
            raise ValueError(f"For type logical channel: {self.__class__.__name__}"
                             f", only 1 data block is supported but {self.m} was passed")
        self.type_1_blocks = input_data_blocks
        self.validate_k_length(1)

        self.type_2_blocks = empty(shape=(self.m, 112), dtype=uint8)
        self.type_2_blocks[0][:-4] = crc16_encoder(input_data_blocks[0])
        self.type_2_blocks[0][-4:] = LOGICAL_CH_TAIL_BITS

        self.type_3_blocks = empty(shape=(self.m, 168), dtype=uint8)
        self.type_3_blocks[0] = rcpc_encoder(self.type_2_blocks[0], 2, 3)

        self.type_4_blocks = empty(shape=(self.m, 168), dtype=uint8)
        self.type_4_blocks[0] = block_interleaver(self.type_3_blocks[0], 13)

        self.type_5_blocks = empty(shape=(self.m, 168), dtype=uint8)
        self.type_5_blocks[0] = scrambler(self.type_4_blocks[0])
        self.validate_k_length(5)

    def decode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Performs decoding of 1 block of type-5 bits in input_data_blocks into 1 block within self.type_1_blocks

        :param self: SCH_HU logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 168, but with only 1 block/row
         to be decoded into self.type_1_blocks of length 92
        :type input_data_blocks: NDArray[uint8]
        """
        self.m = input_data_blocks.shape[0]
        if self.m != 1:
            raise ValueError(f"For type logical channel: {self.__class__.__name__}"
                             f", only 1 data block is supported but {self.m} was passed")
        self.type_5_blocks = input_data_blocks
        self.validate_k_length(5)

        self.type_4_blocks = empty(shape=(self.m, 168), dtype=uint8)
        self.type_4_blocks[0] = descrambler(self.type_5_blocks[0])

        self.type_3_blocks = empty(shape=(self.m, 168), dtype=uint8)
        self.type_3_blocks[0] = block_deinterleaver(self.type_4_blocks[0], 13)

        self.type_2_blocks = empty(shape=(self.m, 112), dtype=uint8)
        self.type_2_blocks[0] = rcpc_decoder(self.type_3_blocks[0], 112, 2, 3)

        self.type_1_blocks = empty(shape=(self.m, 92), dtype=uint8)
        self.type_1_blocks[0], self.crc_result = crc16_decoder(self.type_2_blocks[0][:-4])
        self.validate_k_length(1)


class AACH(ControlChannel):
    '''
    Access Assignment CHannel (AACH)

    The AACH shall be present on all transmitted downlink slots. It shall be used to
    indicate on each physical channel the assignment of the uplink and downlink slots.
    The AACH shall be internal to the MAC.
    '''
    __slots__ = ()
    k1 = 14
    k5 = 30
    n = 1
    channel = ChannelName.AACH_CHANNEL

    def encode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Performs encoding of 1 block of type-1 bits in input_data_blocks into 1 block within self.type_5_blocks

        :param self: AACH logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 14, but with only 1 block/row
         to be encoded into self.type_5_blocks of length 30
        :type input_data_blocks: NDArray[uint8]
        """
        self.m = input_data_blocks.shape[0]
        self.type_1_blocks = input_data_blocks
        self.validate_k_length(1)
        if self.m != 1:
            raise ValueError(f"For type logical channel: {self.__class__.__name__}"
                             f", only 1 data block is supported but {self.m} was passed")

        self.type_2_blocks = empty(shape=(self.m, 30), dtype=uint8)
        self.type_2_blocks[0] = rm3014_encoder(self.type_1_blocks[0])

        self.type_5_blocks = empty(shape=(self.m, 30), dtype=uint8)
        self.type_5_blocks[0] = scrambler(self.type_2_blocks[0], False)
        self.validate_k_length(5)

    def decode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Performs decoding of 1 block of type-5 bits in input_data_blocks into 1 block within self.type_1_blocks

        :param self: AACH logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 30, but with only 1 block/row
         to be decoded into self.type_1_blocks of length 16
        :type input_data_blocks: NDArray[uint8]
        """
        self.m = input_data_blocks.shape[0]
        if self.m != 1:
            raise ValueError(f"For type logical channel: {self.__class__.__name__}"
                             f", only 1 data block is supported but {self.m} was passed")
        self.type_5_blocks = input_data_blocks
        self.validate_k_length(5)
        self.type_2_blocks = empty(shape=(self.m, 30), dtype=uint8)
        self.type_2_blocks[0] = descrambler(self.type_5_blocks[0])

        self.type_1_blocks = empty(shape=(self.m, 14), dtype=uint8)
        self.type_1_blocks[0] = rm3014_decoder(self.type_2_blocks[0])
        self.validate_k_length(1)


class STCH(ControlChannel):
    '''
    STealing CHannel (STCH)

    The STCH is a channel associated to a TCH that temporarily "steals" a part of the associated
    TCH capacity to transmit control messages. It may be used when fast signalling is required.
    In half duplex mode the STCH is unidirectional and has the same direction as the associated TCH.
    '''
    __slots__ = ()
    k1 = 124
    k5 = 216
    n = 1
    channel = ChannelName.STCH_CHANNEL

    def encode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Performs encoding of 1 block of type-1 bits in input_data_blocks into 1 block within self.type_5_blocks

        :param self: STCH logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 124, but with only 1 block/row
         to be encoded into self.type_5_blocks of length 216
        :type input_data_blocks: NDArray[uint8]
        """
        self.m = input_data_blocks.shape[0]
        if self.m != 1:
            raise ValueError(f"For type logical channel: {self.__class__.__name__}"
                             f", only 1 data block is supported but {self.m} was passed")
        self.type_1_blocks = input_data_blocks
        self.validate_k_length(1)

        self.type_2_blocks = empty(shape=(self.m, 144), dtype=uint8)
        self.type_2_blocks[0][:-4] = crc16_encoder(self.type_1_blocks[0])
        self.type_2_blocks[0][-4:] = LOGICAL_CH_TAIL_BITS

        self.type_3_blocks = empty(shape=(self.m, 216), dtype=uint8)
        self.type_3_blocks[0] = rcpc_encoder(self.type_2_blocks[0], 2, 3)

        self.type_4_blocks = empty(shape=(self.m, 216), dtype=uint8)
        self.type_4_blocks[0] = block_interleaver(self.type_3_blocks[0], 101)

        self.type_5_blocks = empty(shape=(self.m, 216), dtype=uint8)
        self.type_5_blocks[0] = scrambler(self.type_4_blocks[0])
        self.validate_k_length(5)

    def decode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Performs decoding of 1 block of type-5 bits in input_data_blocks into 1 block within self.type_1_blocks

        :param self: STCH logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 216, but with only 1 block/row
         to be decoded into self.type_1_blocks of length 124
        :type input_data_blocks: NDArray[uint8]
        """
        self.m = input_data_blocks.shape[0]
        if self.m != 1:
            raise ValueError(f"For type logical channel: {self.__class__.__name__}"
                             f", only 1 data block is supported but {self.m} was passed")
        self.type_5_blocks = input_data_blocks
        self.validate_k_length(5)
        self.type_4_blocks = empty(shape=(self.m, 216), dtype=uint8)
        self.type_4_blocks[0] = descrambler(self.type_5_blocks[0])

        self.type_3_blocks = empty(shape=(self.m, 216), dtype=uint8)
        self.type_3_blocks[0] = block_deinterleaver(self.type_4_blocks[0], 101)

        self.type_2_blocks = empty(shape=(self.m, 144), dtype=uint8)
        self.type_2_blocks[0] = rcpc_decoder(self.type_3_blocks[0], 144, 2, 3)

        self.type_1_blocks = empty(shape=(self.m, 124), dtype=uint8)
        self.type_1_blocks[0], self.crc_result = crc16_decoder(self.type_2_blocks[0][:-4])
        self.validate_k_length(1)

###################################################################################################
# Traffic Channels


class TrafficChannel(LogicalChannelVD):
    '''
    Parent wrapping class for the child traffic channel classes. Used to allow for easy grouping of child classes in
    burst building.
    '''
    __slots__ = ()
    channel_type = ChannelKind.TRAFFIC_TYPE
    k5 = 432

    def __init__(self, n: int = 1, seed_seq: SeedSequence | None = None):
        super().__init__(seed_seq)
        self.n = n
        if self.n not in [1, 2, 4, 8]:
            raise ValueError(f"The passed n - interleaving value of {self.n} is not valid.")


class TCH_S(TrafficChannel):  # pylint: disable=invalid-name
    '''
    Speech Traffic Channel (TCH/S)

    The traffic channels shall carry user information, defined for speech.
    '''
    slot_length = ""
    channel = ChannelName.TCH_S_CHANNEL

    def __init__(self, slot_length: Literal[SlotLength.FULL_SUBSLOT] |
                 Literal[SlotLength.HALF_SUBSLOT] = SlotLength.FULL_SUBSLOT,
                 n: int = 1,
                 seed_seq: SeedSequence | None = None):
        super().__init__(n, seed_seq)
        self.slot_length = slot_length
        if self.slot_length not in (SlotLength.HALF_SUBSLOT, SlotLength.FULL_SUBSLOT):
            raise ValueError(f"The passed slot length value of {self.slot_length} is not of: 'half' or 'full' ")
        if self.n not in [1]:
            raise ValueError(f"The passed n - interleaving value of {self.n}"
                             f" is not valid for {self.__class__.__name__}")
        self.k1 = 432 if self.slot_length == SlotLength.FULL_SUBSLOT else 216
        self.k5 = 432 if self.slot_length == SlotLength.FULL_SUBSLOT else 216

    def encode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Performs encoding of M blocks of type-1 bits in input_data_blocks into M blocks within self.type_5_blocks

        :param self: TCH_S logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 432, M blocks/rows
         to be encoded into M self.type_5_blocks of length 432 if a full slot or 216 (first 216 type-1 are dropped)
         if half slot in the case of a stolen block A, for control purposes via STCH.
        :type input_data_blocks: NDArray[uint8]
        """
        self.m = input_data_blocks.shape[0]
        self.type_1_blocks = input_data_blocks.copy()
        self.validate_k_length(1)
        if self.slot_length == SlotLength.FULL_SUBSLOT:
            self.type_4_blocks = input_data_blocks
            self.type_5_blocks = empty(shape=(self.m, 432), dtype=uint8)
            for i in range(self.m):
                self.type_5_blocks[i] = scrambler(self.type_4_blocks[i])

        elif self.slot_length == SlotLength.HALF_SUBSLOT:
            self.type_3_blocks = input_data_blocks
            self.type_4_blocks = empty(shape=(self.m, 216), dtype=uint8)
            self.type_5_blocks = empty(shape=(self.m, 216), dtype=uint8)
            for i in range(self.m):
                self.type_4_blocks[i] = block_interleaver(self.type_3_blocks[i], 101)
                self.type_5_blocks[i] = scrambler(self.type_4_blocks[i])

        self.validate_k_length(5)

    def decode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Performs decoding of M blocks of type-5 bits in input_data_blocks into M blocks within self.type_1_blocks

        :param self: TCH_S logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 216 or 432, with M blocks/rows
         to be decoded into M self.type_1_blocks of length 216 or 432. In the case of a stolen block A, for control
         purposes via STCH, the self.type_1_blocks is only 216 bits long and input_data_blocks
         has only 216 bits per row/block.
        :type input_data_blocks: NDArray[uint8]
        """
        self.m = input_data_blocks.shape[0]
        self.type_5_blocks = input_data_blocks.copy()
        self.validate_k_length(5)
        self.type_4_blocks = empty(shape=(self.m, self.k5), dtype=uint8)
        if self.slot_length == SlotLength.HALF_SUBSLOT:
            self.type_3_blocks = empty(shape=(self.m, self.k1), dtype=uint8)
        for i in range(self.m):
            self.type_4_blocks[i] = descrambler(self.type_5_blocks[i])
            if self.slot_length == SlotLength.HALF_SUBSLOT:
                self.type_3_blocks[i] = block_deinterleaver(self.type_4_blocks[-1], 101)

        if self.slot_length == SlotLength.FULL_SUBSLOT:
            self.type_1_blocks = self.type_4_blocks
        elif self.slot_length == SlotLength.HALF_SUBSLOT:
            self.type_1_blocks = self.type_3_blocks

        self.validate_k_length(1)

    def steal_block_a(self):
        """
        In the case of the MAC frame stealling during speech traffic,
        Block A (the first 216 type 1 bits), is stolen and discarded, the remaining 216 bits of Block B are re-encoded
        and transmitted alongside 216 bits of STCH, the result is a effective loss of speech data with no recovery path

        :param self: TCH_S logical channel
        """
        # in the case we are allocating bursts and we must steal a traffic channel with a full slot TCH/S,
        # we must remap into a half one
        # this method just remaps an existing full slot TCH/S into a halve one, discarding block A bits
        self.slot_length = SlotLength.HALF_SUBSLOT
        self.k1 = 216
        self.k5 = 216
        self.type_1_blocks[0][:216] = self.type_1_blocks[0][216:432]
        self.type_1_blocks.resize(1, 216)
        self.encode_type5_bits(self.type_1_blocks)


class TCH_7_2(TrafficChannel):  # pylint: disable=invalid-name
    '''
    7,2 kbit/s net rate (TCH/7.2)

    The traffic channels shall carry user information. Different traffic channels are defined for
    speech or data applications and for different data message speeds
    '''
    __slots__ = ()
    k1 = 432
    k5 = 432
    channel = ChannelName.TCH_7_2_CHANNEL

    def __init__(self, n: int = 1, seed_seq: SeedSequence | None = None):
        super().__init__(n, seed_seq)
        if self.n not in [1]:
            raise ValueError(f"The passed n - interleaving value of {self.n}"
                             f" is not valid for {self.__class__.__name__}")

    def encode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Performs encoding of M blocks of type-1 bits in input_data_blocks into M blocks within self.type_5_blocks

        :param self: TCH_7_2 logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 432, M blocks/rows
         to be encoded into M self.type_5_blocks of length 432
        :type input_data_blocks: NDArray[uint8]
        """
        self.m = input_data_blocks.shape[0]
        self.type_1_blocks = input_data_blocks
        self.validate_k_length(1)
        self.type_4_blocks = self.type_1_blocks

        self.type_5_blocks = empty(shape=(self.m, self.k5), dtype=uint8)
        for i in range(self.m):
            self.type_5_blocks[i] = scrambler(self.type_4_blocks[i])

        self.validate_k_length(5)

    def decode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Performs decoding of M blocks of type-5 bits in input_data_blocks into M blocks within self.type_1_blocks

        :param self: TCH_7_2 logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 432, with M blocks/rows
         to be decoded into M self.type_1_blocks of length 432.
        :type input_data_blocks: NDArray[uint8]
        """
        self.m = input_data_blocks.shape[0]
        self.type_5_blocks = input_data_blocks
        self.validate_k_length(5)
        self.type_4_blocks = empty(shape=(self.m, self.k5), dtype=uint8)

        for i in range(self.m):
            self.type_4_blocks[i] = descrambler(self.type_5_blocks[i])

        self.type_1_blocks = self.type_4_blocks
        self.validate_k_length(1)


class TCH_4_8(TrafficChannel):  # pylint: disable=invalid-name
    '''
    4,8 kbit/s net rate (TCH/4.8)

    The traffic channels shall carry user information. Different traffic channels are defined for
    speech or data applications and for different data message speeds. Interleaving of depths n = 1,4, or 8 possible.
    '''
    __slots__ = ()
    k1 = 288
    k5 = 432
    channel = ChannelName.TCH_4_8_CHANNEL

    def __init__(self, n: int = 1, seed_seq: SeedSequence | None = None):
        super().__init__(n, seed_seq)
        if self.n not in [1, 4, 8]:
            raise ValueError(f"The passed n - interleaving value of {self.n}"
                             f" is not valid for {self.__class__.__name__}")

    def encode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Performs encoding of M blocks of type-1 bits in input_data_blocks into (N+M-1) blocks within self.type_5_blocks
        N is configured during initialization or can be changed afterwords and corresponds to the block interleaving
        amount with values [1, 4, 8]

        :param self: TCH_4_8 logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 288, M blocks/rows
         to be encoded into N+M-1 self.type_5_blocks of length 432
        :type input_data_blocks: NDArray[uint8]
        """
        self.m = input_data_blocks.shape[0]
        self.type_1_blocks = input_data_blocks
        self.validate_k_length(1)
        self.type_2_blocks = empty(shape=(self.m, 292), dtype=uint8)
        self.type_3_blocks = empty(shape=(self.m, 432), dtype=uint8)
        for i in range(self.m):
            self.type_2_blocks[i][:-4] = self.type_1_blocks[i]
            self.type_2_blocks[i][-4:] = LOGICAL_CH_TAIL_BITS
            self.type_3_blocks[i] = rcpc_encoder(self.type_2_blocks[i], 292, 432)

        self.type_4_blocks = n_block_interleaver(self.type_3_blocks, self.n)
        self.type_5_blocks = empty(shape=((self.m+self.n-1), 432), dtype=uint8)

        # blocks are scrambled individually
        for i in range((self.m+self.n-1)):
            self.type_5_blocks[i] = scrambler(self.type_4_blocks[i])

        self.validate_k_length(5)

    def decode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Performs decoding of L blocks of type-5 bits in input_data_blocks into M blocks within self.type_1_blocks, with
        the relationship M = (L-N+1), where M is number of input transmitted data blocks, and N is the interleaving
        value, which is configured during initialization or can be changed afterwords with values [1, 4, 8]

        :param self: TCH_4_8 logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 432, with L blocks/rows
         to be decoded into M (L-N+1) self.type_1_blocks of length 292.
        :type input_data_blocks: NDArray[uint8]
        """
        self.m = len(input_data_blocks) + 1 - self.n
        self.type_5_blocks = input_data_blocks
        self.validate_k_length(5)

        self.type_4_blocks = empty(shape=((self.m+self.n-1), 432), dtype=uint8)
        # blocks are scrambled individually
        for i in range((self.m+self.n-1)):
            self.type_4_blocks[i] = descrambler(self.type_5_blocks[i])

        self.type_3_blocks = n_block_deinterleaver(self.type_4_blocks, self.m, self.n)

        self.type_2_blocks = empty(shape=(self.m, 292), dtype=uint8)
        self.type_1_blocks = empty(shape=(self.m, 288), dtype=uint8)

        for i in range(self.m):
            self.type_2_blocks[i] = rcpc_decoder(self.type_3_blocks[i], 292, 292, 432)
            self.type_1_blocks[i] = self.type_2_blocks[i][:-4]

        self.validate_k_length(1)


class TCH_2_4(TrafficChannel):  # pylint: disable=invalid-name
    '''
    2,4 kbit/s net rate (TCH/2.4)

    The traffic channels shall carry user information. Different traffic channels are defined for
    speech or data applications and for different data message speeds. Interleaving of depths n = 1,4, or 8 possible.
    '''
    __slots__ = ()
    k1 = 144
    k5 = 432
    channel = ChannelName.TCH_2_4_CHANNEL

    def __init__(self, n: int = 1, seed_seq: SeedSequence | None = None):
        super().__init__(n, seed_seq)
        if self.n not in [1, 4, 8]:
            raise ValueError(f"The passed n - interleaving value of {self.n}"
                             f" is not valid for {self.__class__.__name__}")

    def encode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Performs encoding of M blocks of type-1 bits in input_data_blocks into (N+M-1) blocks within self.type_5_blocks
        N is configured during initialization or can be changed afterwords and corresponds to the block interleaving
        amount with values of [1, 4, 8]

        :param self: TCH_2_4 logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 144, M blocks/rows
         to be encoded into N+M-1 self.type_5_blocks of length 432
        :type input_data_blocks: NDArray[uint8]
        """
        self.m = input_data_blocks.shape[0]
        self.type_1_blocks = input_data_blocks
        self.validate_k_length(1)

        self.type_2_blocks = empty(shape=((self.m), 148), dtype=uint8)
        self.type_3_blocks = empty(shape=((self.m), 432), dtype=uint8)
        for i in range(self.m):
            self.type_2_blocks[i][:-4] = self.type_1_blocks[i]
            self.type_2_blocks[i][-4:] = LOGICAL_CH_TAIL_BITS
            self.type_3_blocks[i] = rcpc_encoder(self.type_2_blocks[i], 148, 432)

        self.type_4_blocks = n_block_interleaver(self.type_3_blocks, self.n)
        self.type_5_blocks = empty(shape=((self.m+self.n-1), 432), dtype=uint8)

        # blocks are scrambled individually
        for i in range((self.m+self.n-1)):
            self.type_5_blocks[i] = scrambler(self.type_4_blocks[i])

        self.validate_k_length(5)

    def decode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Performs decoding of L blocks of type-5 bits in input_data_blocks into M blocks within self.type_1_blocks, with
        the relationship M = (L-N+1), where M is number of input transmitted data blocks, and N is the interleaving
        value, which is configured during initialization or can be changed afterwords with values [1, 4, 8]

        :param self: TCH_2_4 logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 432, with L blocks/rows
         to be decoded into M (L-N+1) self.type_1_blocks of length 144.
        :type input_data_blocks: NDArray[uint8]
        """
        self.m = input_data_blocks.shape[0] + 1 - self.n
        self.type_5_blocks = input_data_blocks
        self.validate_k_length(5)

        self.type_4_blocks = empty(shape=((self.m+self.n-1), 432), dtype=uint8)
        # blocks are scrambled individually
        for i in range((self.m+self.n-1)):
            self.type_4_blocks[i] = descrambler(self.type_5_blocks[i])

        self.type_3_blocks = n_block_deinterleaver(self.type_4_blocks, self.m, self.n)

        self.type_2_blocks = empty(shape=(self.m, 148), dtype=uint8)
        self.type_1_blocks = empty(shape=(self.m, 144), dtype=uint8)

        for i in range(self.m):
            self.type_2_blocks[i] = rcpc_decoder(self.type_3_blocks[i], 148, 148, 432)
            self.type_1_blocks[i] = self.type_2_blocks[i][:-4]

        self.validate_k_length(1)


###################################################################################################
# Linearization Channels

class LinearizationChannel(LogicalChannelVD):
    '''
    Parent wrapping class for the child linearization channel classes. Used to allow for easy grouping of child
    classes in burst building.
    '''
    __slots__ = ()
    channel_type = ChannelKind.LINEARIZATION_TYPE


###################################################################################################
class CLCH(LinearizationChannel):
    '''
    Common Linearization CHannel (CLCH)

    up-link, shared by all the MSs;
    '''
    __slots__ = ()
    k1 = 206
    k5 = 206
    n = 1
    channel = ChannelName.CLCH_CHANNEL

    def __init__(self, seed_seq: SeedSequence | None = None):
        super().__init__(seed_seq)
        self.m = 1

    def encode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Simply copies 1 block of type-1 bits in input_data_blocks into 1 block within self.type_5_blocks directly, no
        encoding is performed.

        :param self: CLCH logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 206, but with only 1 block/row
         to be copied into self.type_5_blocks of length 206
        :type input_data_blocks: NDArray[uint8]
        """
        self.type_1_blocks = input_data_blocks
        self.validate_k_length(1)
        self.type_5_blocks = self.type_1_blocks
        self.validate_k_length(5)

    def decode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Simply copies 1 block of type-5 bits from input_data_blocks into 1 block within self.type_1_blocks directly, no
        encoding is performed.

        :param self: CLCH logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 206, but with only 1 block/row
         to be copied into self.type_1_blocks of length 206
        :type input_data_blocks: NDArray[uint8]
        """
        self.type_5_blocks = input_data_blocks
        self.validate_k_length(5)
        self.type_1_blocks = self.type_5_blocks
        self.validate_k_length(1)


class BLCH(LinearizationChannel):
    '''
    BS Linearization CHannel (BLCH)

    downlink, used by the BS
    '''
    __slots__ = ()
    k1 = 216
    k5 = 216
    n = 1
    channel = ChannelName.BLCH_CHANNEL

    def __init__(self, seed_seq: SeedSequence | None = None):
        super().__init__(seed_seq)
        self.m = 1

    def encode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Simply copies 1 block of type-1 bits in input_data_blocks into 1 block within self.type_5_blocks directly, no
        encoding is performed.

        :param self: BLCH logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 216, but with only 1 block/row
         to be copied into self.type_5_blocks of length 216
        :type input_data_blocks: NDArray[uint8]
        """
        self.type_1_blocks = input_data_blocks
        self.validate_k_length(1)
        self.type_5_blocks = self.type_1_blocks
        self.validate_k_length(5)

    def decode_type5_bits(self, input_data_blocks: NDArray[uint8]):
        """
        Simply copies 1 block of type-5 bits from input_data_blocks into 1 block within self.type_1_blocks directly, no
        encoding is performed.

        :param self: BLCH logical channel
        :param input_data_blocks: 2 dimensional input binary uint8 array of length 216, but with only 1 block/row
         to be copied into self.type_1_blocks of length 216
        :type input_data_blocks: NDArray[uint8]
        """
        self.type_5_blocks = input_data_blocks
        self.validate_k_length(5)
        self.type_1_blocks = self.type_5_blocks
        self.validate_k_length(1)
