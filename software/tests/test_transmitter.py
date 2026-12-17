# type: ignore
# pylint: skip-file
# flake8: noqa
import sys
import pytest
import numpy as np
from pathlib import Path
from typing import Literal
module_path = Path(__file__).resolve().parent.parent
if str(module_path) not in sys.path:
    sys.path.append(str(module_path))
import src.tetraphymac.logical_channels as tetraLch
import src.tetraphymac.physical_channels as tetraPhy
import src.tetraphymac.transmitter as tetraTx
import src.tetraphymac.tx_rx_utilities as tetraUtil
import src.tetraphymac.constants as tetraConstants
import src.tetraphymac.measurements as tetraMeas
import src.tetraphymac.simulation_streaming as tetraStream

from src.tetraphymac.constants import StreamPosition as sp
from src.tetraphymac.simulation_streaming import BurstBlock, TETRA_DEFAULT_TP_PHY, TETRA_DEFAULT_CP_PHY, InvalidBurstBlockContinuityError
from src.tetraphymac.physical_channels import TDMATime

StreamPositionLiteral = Literal["START", "MIDDLE", "END", "ISOLATED", "SSN1", "SSN2"]


def build_ul_test_burst_block_list(stream_pos_list: list[StreamPositionLiteral],
                                   null_pos_list: list[tuple[int, int]] | None = None,
                                   already_tx_list: list[int] | None = None,
                                   start_time: TDMATime | None = None) -> list[BurstBlock]:

    # We could assume they are sorted but its easier to just sort now based on insertion/tx index
    # Also assume there are no duplicates (less likely)
    if null_pos_list is not None:
        null_pos_list = sorted(null_pos_list, key=lambda x: x[0])

    if already_tx_list is not None:
        already_tx_list = sorted(already_tx_list)
    
    if start_time is None:
        start_time = TDMATime()
    else:
        start_time = start_time.copy()

    null_index = 0
    txd_index = 0
    burst_list: list[BurstBlock] = []

    for burst_index, burst_type in enumerate(stream_pos_list):
        if null_pos_list is not None and null_index < len(null_pos_list):
            if null_pos_list[null_index][0] == burst_index:
                start_time += null_pos_list[null_index][1]
                null_index += 1

        if burst_type == "SSN2":
            if start_time.subslot != 2:
                start_time += 1
        else:
            if start_time.subslot != 1:
                start_time += 1
        match burst_type:
            # For this function's usage, we will just use a basic traffic uplink type,
            # for subslot bursts they will be control uplink bursts
            # for isolated ones, just traffic ones
            # for testing purposes this does not matter much, default phy channels will be used
            case "START":
                pkt_traffic_ch = tetraLch.TCH_4_8(n=1)
                pkt_traffic_ch.encode_type5_bits(pkt_traffic_ch.generate_rnd_input(1))
                ul_tp_burst = tetraPhy.NormalUplinkBurst(TETRA_DEFAULT_TP_PHY, start_time)
                burst_modulation_bits = ul_tp_burst.construct_burst_sequence(pkt_traffic_ch, None,
                                                                             (True, False))
                burst_block = BurstBlock(ul_tp_burst, (pkt_traffic_ch,), (0,),
                                         sp.START_BURST, burst_modulation_bits)
                burst_list.append(burst_block)
                start_time += 2
            case "MIDDLE":
                pkt_traffic_ch = tetraLch.TCH_4_8(n=1)
                pkt_traffic_ch.encode_type5_bits(pkt_traffic_ch.generate_rnd_input(1))
                ul_tp_burst = tetraPhy.NormalUplinkBurst(TETRA_DEFAULT_TP_PHY, start_time)
                burst_modulation_bits = ul_tp_burst.construct_burst_sequence(pkt_traffic_ch, None,
                                                                             (False, False))
                burst_block = BurstBlock(ul_tp_burst, (pkt_traffic_ch,), (0,),
                                         sp.MIDDLE_BURST, burst_modulation_bits)
                burst_list.append(burst_block)
                start_time += 2
            case "END":
                pkt_traffic_ch = tetraLch.TCH_4_8(n=1)
                pkt_traffic_ch.encode_type5_bits(pkt_traffic_ch.generate_rnd_input(1))
                ul_tp_burst = tetraPhy.NormalUplinkBurst(TETRA_DEFAULT_TP_PHY, start_time)
                burst_modulation_bits = ul_tp_burst.construct_burst_sequence(pkt_traffic_ch, None,
                                                                                (False, True))
                burst_block = BurstBlock(ul_tp_burst, (pkt_traffic_ch,), (0,),
                                            sp.END_BURST, burst_modulation_bits)
                burst_list.append(burst_block)
                start_time += 2
            case "ISOLATED":
                pkt_traffic_ch = tetraLch.TCH_4_8(n=1)
                pkt_traffic_ch.encode_type5_bits(pkt_traffic_ch.generate_rnd_input(1))
                ul_tp_burst = tetraPhy.NormalUplinkBurst(TETRA_DEFAULT_TP_PHY, start_time)
                burst_modulation_bits = ul_tp_burst.construct_burst_sequence(pkt_traffic_ch, None,
                                                                                (True, True))
                burst_block = BurstBlock(ul_tp_burst, (pkt_traffic_ch,), (0,),
                                            sp.ISOLATED_BURST, burst_modulation_bits)
                burst_list.append(burst_block)
                start_time += 2
            case "SSN1":
                pkt_control_ch = tetraLch.SCH_HU()
                pkt_control_ch.encode_type5_bits(pkt_control_ch.generate_rnd_input(1))
                ul_cp_burst = tetraPhy.ControlUplink(TETRA_DEFAULT_CP_PHY, start_time)
                burst_modulation_bits = ul_cp_burst.construct_burst_sequence(pkt_control_ch)

                burst_block = BurstBlock(ul_cp_burst, (pkt_control_ch,), (0,),
                                        sp.ISOLATED_BURST, burst_modulation_bits)
                burst_list.append(burst_block)
                start_time += 1
            case "SSN2":
                pkt_control_ch = tetraLch.SCH_HU()
                pkt_control_ch.encode_type5_bits(pkt_control_ch.generate_rnd_input(1))
                ul_cp_burst = tetraPhy.ControlUplink(TETRA_DEFAULT_CP_PHY, start_time)
                burst_modulation_bits = ul_cp_burst.construct_burst_sequence(pkt_control_ch)

                burst_block = BurstBlock(ul_cp_burst, (pkt_control_ch,), (0,),
                                        sp.ISOLATED_BURST, burst_modulation_bits)
                burst_list.append(burst_block)
                start_time += 1
            case _:
                raise ValueError(f"Passed stream_pos_list entry is invalid, expected value in: {StreamPositionLiteral}")

        if already_tx_list is not None and txd_index < len(already_tx_list):
            if already_tx_list[txd_index] == burst_index:
                burst_list[-1].samples = np.zeros(1, dtype=np.complex128)
                txd_index += 1

    return burst_list


def build_ul_burst_block_list_with_nulls_inserted(stream_pos_list: list[StreamPositionLiteral],
                                                  null_pos_list: list[tuple[int, int]] | None = None,
                                                  already_tx_list: list[int] | None = None,
                                                  start_time: TDMATime | None = None,
                                                  first_burst_is_previous: bool = False,
                                                  last_burst_is_lookahead: bool = False) -> list[BurstBlock]:
    if start_time is None:
        start_time = TDMATime()

    burst_list = build_ul_test_burst_block_list(stream_pos_list, null_pos_list, already_tx_list, start_time)

    if first_burst_is_previous:
        previous_burst = burst_list[0]
        prev_end_time = burst_list[0].end_time
    else:
        previous_burst = None
        prev_end_time = start_time

    if last_burst_is_lookahead:
        lookahead_burst = burst_list[-1]
    else:
        lookahead_burst = None

    effective_burst_list = burst_list[0 if previous_burst is None else 1:
                                      len(burst_list) if lookahead_burst is None else len(burst_list)-1]

    if lookahead_burst is not None:
        # Basically if there is a timegap between the lookahead found, we dont have analog lookahead
        if lookahead_burst.start_time != effective_burst_list[-1].end_time:
            lookahead_burst = None

    null_periods = tetraStream.identify_null_burst_block_list_periods(effective_burst_list, prev_end_time)

    effective_burst_list = tetraStream.insert_null_bursts_into_burst_block_list(effective_burst_list,
                                                                                null_periods)

    return effective_burst_list, previous_burst, lookahead_burst

if __name__ == '__main__':
    # Continuous fullslot transmission
    burst_list = build_ul_test_burst_block_list(["START", "MIDDLE", "MIDDLE", "END"])

    for burst in burst_list:
        print(burst.print_short())
        #print(burst)
    print()

    # Previously transmitted blocks including an invalid TX sequence
    burst_list = build_ul_test_burst_block_list(["START", "MIDDLE", "MIDDLE", "END", "SSN1"],
                                                  already_tx_list=[0, 1, 3])

    for burst in burst_list:
        #print(burst)
        print(burst.print_short())
    print()

    # Custom starting time with unsorted indices and invalid continuity
    burst_list = build_ul_test_burst_block_list(["START", "ISOLATED", "SSN2", "MIDDLE"],
                                                  null_pos_list=[(3, 2), (1, 2)],
                                                  already_tx_list=[2, 0],
                                                  start_time=TDMATime(frame=3, timeslot=4))

    for burst in burst_list:
        print(burst)
        #print(burst.print_short())
    print()


def test_validate_burst_block_list_ordering():
    # 1. Verify out of order
    burst_list = build_ul_test_burst_block_list(["ISOLATED"], start_time=TDMATime(timeslot=3))
    burst_list.extend(build_ul_test_burst_block_list(["ISOLATED"]))
    with pytest.raises(ValueError):
        tetraStream.validate_burst_block_list_ordering(burst_list)
    # 2. Verify overlap
    burst_list = build_ul_test_burst_block_list(["ISOLATED"], start_time=TDMATime(timeslot=3))
    burst_list.extend(build_ul_test_burst_block_list(["ISOLATED"]))
    with pytest.raises(ValueError):
        tetraStream.validate_burst_block_list_ordering(burst_list)
    # 3. Verify correct ordering pass
    burst_list = build_ul_test_burst_block_list(["START", "MIDDLE", "MIDDLE", "END"])
    tetraStream.validate_burst_block_list_ordering(burst_list)


def test_validate_previous_burst_continuity():
    validate = tetraTx.RFTransmitter._validate_previous_burst_continuity

    # 1. No previous tx, START burst - flush True, analog flush true
    burst_list = build_ul_test_burst_block_list(["START"])
    assert validate(None, burst_list[0]) == (True, True)

    # 2. No previous transmission, ISOLATED burst - digital flush True, analog flush true
    burst_list = build_ul_test_burst_block_list(["ISOLATED"])
    assert validate(None, burst_list[0]) == (True, True)

    # 3. No previous transmission, MIDDLE burst - digital flush True, analog flush true
    burst_list = build_ul_test_burst_block_list(["MIDDLE"])
    with pytest.raises(ValueError):
        validate(None, burst_list[0])

    # 4. Valid Previous START -> MIDDLE continuation - digital flush False, analog false
    burst_list = build_ul_test_burst_block_list(["START", "MIDDLE"])
    assert validate(burst_list[0].get_metadata(), burst_list[1]) == (False, False)

    # 5. Valid preivious MIDDLE -> END continuation - digital flush False, analog false
    burst_list = build_ul_test_burst_block_list(["MIDDLE", "END"])
    assert validate(burst_list[0].get_metadata(), burst_list[1]) == (False, False)

    # 6. Valid previous END -> ISOLATED transmission - digital flush True, analog false
    burst_list = build_ul_test_burst_block_list(["END", "ISOLATED"])
    assert validate(burst_list[0].get_metadata(), burst_list[1]) == (True, False)

    # 7. Invalid ISOLATED -> MIDDLE continuation - error burst discont.
    burst_list = build_ul_test_burst_block_list(["ISOLATED", "MIDDLE"])
    with pytest.raises(ValueError):
        validate(burst_list[0].get_metadata(), burst_list[1])

    # 8. Continuous transmission with temporal gap - error time discont.
    burst_list = build_ul_test_burst_block_list(
        ["MIDDLE", "MIDDLE"], null_pos_list=[(1, 2)])
    with pytest.raises(ValueError):
        validate(burst_list[0].get_metadata(), burst_list[1])

    # 9. Interrupted continuous transmission with no gap - burst discont.
    burst_list = build_ul_test_burst_block_list(["MIDDLE", "START"])
    with pytest.raises(ValueError):
        validate(burst_list[0].get_metadata(), burst_list[1])

    # 10. Interrupted continous transmission with insufficient gap - error, re-tx gap too small
    burst_list = build_ul_test_burst_block_list(
        ["MIDDLE", "SSN2"])
    with pytest.raises(ValueError):
        validate(burst_list[0].get_metadata(), burst_list[1])

    # 11. Interrupted continuous transmission with sufficient gap - digital Flush true, analog flush true
    burst_list = build_ul_test_burst_block_list(
        ["MIDDLE", "START"], null_pos_list=[(1, 2)])
    assert validate(burst_list[0].get_metadata(), burst_list[1]) == (True, True)

    # 12. Valid same-start retransmission with independent modulation - digital flush true, analog flush True, retrans.
    previous_burst = build_ul_test_burst_block_list(["MIDDLE"])[0]
    current_burst = build_ul_test_burst_block_list(["START"])[0]
    assert validate(previous_burst.get_metadata(), current_burst) == (True, True)

    # 13. Invalid same-start retransmission requiring continuity - edge case error
    previous_burst = build_ul_test_burst_block_list(["MIDDLE"])[0]
    current_burst = build_ul_test_burst_block_list(["MIDDLE"])[0]
    with pytest.raises(ValueError):
        validate(previous_burst.get_metadata(), current_burst)


def test_get_target_and_lookahead_list_indices():
    get_indicies = tetraTx.RFTransmitter._get_target_and_lookahead_list_indices

    # BOTH ERROR TESTS
    # 1. Insufficent burst blocks provided for streaming error
    burst_list = build_ul_test_burst_block_list(["MIDDLE"])
    with pytest.raises(ValueError):
        _ = get_indicies(burst_list, 'ALL')

    # 2. Couldn't find burst block within list to transmit error, empty list
    burst_list = []
    with pytest.raises(ValueError):
        _ = get_indicies(burst_list, 'ALL')

    # 2. Couldn't find burst block within list to transmit error, all tx'd
    burst_list = build_ul_test_burst_block_list(["ISOLATED"], already_tx_list=[0])
    with pytest.raises(ValueError):
        _ = get_indicies(burst_list, 'ALL')

    # 3. Subsequent bursts blocks (later on in list) are transmitted error
    burst_list = build_ul_test_burst_block_list(["ISOLATED", "ISOLATED"],
                                                already_tx_list=[1])
    with pytest.raises(ValueError):
        _ = get_indicies(burst_list, 'ALL')

    # ONE_BURST MODE TESTS
    
    # 4. Confirm that lookahead continuity is checked, discont. in stream pos, error
    burst_list = build_ul_test_burst_block_list(["MIDDLE", "ISOLATED"])
    with pytest.raises(InvalidBurstBlockContinuityError):
        _ = get_indicies(burst_list, 'ONE_BURST')

    # 5. Confirm that lookahead continuity is checked, discont. in time, error
    burst_list = build_ul_test_burst_block_list(["MIDDLE", "END"],
                                                null_pos_list=[(1,2)])
    with pytest.raises(InvalidBurstBlockContinuityError):
        _ = get_indicies(burst_list, 'ONE_BURST')

     # 6. Confirm only the first burst is selected
    burst_list = build_ul_test_burst_block_list(
        ["START", "MIDDLE", "MIDDLE", "END"])
    assert get_indicies(burst_list, 'ONE_BURST') == (0, 0)

    # 7. Confirm previously transmitted bursts are skipped
    burst_list = build_ul_test_burst_block_list(
        ["START", "MIDDLE", "MIDDLE", "END"],
        already_tx_list=[0, 1])
    assert get_indicies(burst_list, 'ONE_BURST') == (2, 2)

    # 8. Confirm isolated burst does not require lookahead
    burst_list = build_ul_test_burst_block_list(["ISOLATED"])
    assert get_indicies(burst_list, 'ONE_BURST') == (0, 0)

    # 9. Confirm adjacent subslot bursts are handled independently
    burst_list = build_ul_test_burst_block_list(["SSN1", "SSN2"])
    assert get_indicies(burst_list, 'ONE_BURST') == (0, 0)

    # 10. Confirm continuity checks do not extend beyond lookahead
    burst_list = build_ul_test_burst_block_list(
        ["START", "MIDDLE", "ISOLATED"])
    assert get_indicies(burst_list, 'ONE_BURST') == (0, 0)

    # ALL MODE TESTS

    # 11. Confirm continuity is checked throughout the section
    burst_list = build_ul_test_burst_block_list(
        ["START", "MIDDLE", "ISOLATED"])
    with pytest.raises(InvalidBurstBlockContinuityError):
        _ = get_indicies(burst_list, 'ALL')

    # 12. Confirm temporal continuity is checked throughout the section
    burst_list = build_ul_test_burst_block_list(
        ["START", "MIDDLE", "END"],
        null_pos_list=[(2, 2)])
    with pytest.raises(InvalidBurstBlockContinuityError):
        _ = get_indicies(burst_list, 'ALL')

    # 13. Confirm complete continuous section is selected
    burst_list = build_ul_test_burst_block_list(
        ["START", "MIDDLE", "MIDDLE", "END"])
    assert get_indicies(burst_list, 'ALL') == (0, 3)

    # 14. Confirm final MIDDLE burst is reserved for lookahead
    burst_list = build_ul_test_burst_block_list(
        ["START", "MIDDLE", "MIDDLE"])
    assert get_indicies(burst_list, 'ALL') == (0, 1)

    # 15. Confirm final START burst is reserved for lookahead
    burst_list = build_ul_test_burst_block_list(
        ["ISOLATED", "START"])
    assert get_indicies(burst_list, 'ALL') == (0, 0)

    # 16. Confirm previously transmitted bursts are skipped
    burst_list = build_ul_test_burst_block_list(
        ["START", "MIDDLE", "MIDDLE", "END"],
        already_tx_list=[0, 1])
    assert get_indicies(burst_list, 'ALL') == (2, 3)

    # 17. Confirm prefix skipping and lookahead reservation together
    burst_list = build_ul_test_burst_block_list(
        ["START", "MIDDLE", "MIDDLE", "MIDDLE"],
        already_tx_list=[0, 1])
    assert get_indicies(burst_list, 'ALL') == (2, 2)

    # 18. Confirm continuity is validated before lookahead reservation
    burst_list = build_ul_test_burst_block_list(
        ["ISOLATED", "MIDDLE"])
    with pytest.raises(InvalidBurstBlockContinuityError):
        _ = get_indicies(burst_list, 'ALL')

    # 19. Confirm multiple independent sections are selected
    burst_list = build_ul_test_burst_block_list(
        ["START", "MIDDLE", "END", "SSN1", "SSN2", "ISOLATED"],
        null_pos_list=[(5, 2)])
    assert get_indicies(burst_list, 'ALL') == (0, 5)


def test_identify_null_burst_block_list_periods():
    identify_nulls = tetraStream.identify_null_burst_block_list_periods

    # 1. Confirm no null periods for contiguous bursts
    burst_list = build_ul_test_burst_block_list(
        ["ISOLATED", "SSN1", "SSN2", "ISOLATED"])

    assert identify_nulls(burst_list) == []

    # 2. Confirm multiple internal null periods and insertion indices
    burst_list = build_ul_test_burst_block_list(
        ["ISOLATED", "ISOLATED", "SSN2", "ISOLATED"],
        null_pos_list=[(1, 2)])

    assert identify_nulls(burst_list) == [
        (TDMATime(absolute_counter=2),
         TDMATime(absolute_counter=4), 1),

        (TDMATime(absolute_counter=6),
         TDMATime(absolute_counter=7), 2)]

    # 3. Confirm leading and internal null period detection
    burst_list = build_ul_test_burst_block_list(
        ["ISOLATED", "ISOLATED", "SSN1", "SSN2"],
        null_pos_list=[(0, 2), (1, 4), (3, 2)])

    assert identify_nulls(burst_list, previous_burst_end_time=TDMATime()) == [
        (TDMATime(absolute_counter=0),
         TDMATime(absolute_counter=2), 0),

        (TDMATime(absolute_counter=4),
         TDMATime(absolute_counter=8), 1),

        (TDMATime(absolute_counter=11),
         TDMATime(absolute_counter=13), 3)]


def test_insert_null_bursts_into_burst_block_list():
    identify_nulls = tetraStream.identify_null_burst_block_list_periods
    insert_nulls = tetraStream.insert_null_bursts_into_burst_block_list

    # 1. No null periods original burst sequence preserved
    burst_list = build_ul_test_burst_block_list(
        ["ISOLATED", "SSN1", "SSN2"])

    result = insert_nulls(burst_list, identify_nulls(burst_list))

    assert len(result) == len(burst_list)

    for index in range(len(burst_list)):
        assert result[index] is burst_list[index]

    # 2. Fullslot null periods
    burst_list = build_ul_test_burst_block_list(
        ["ISOLATED", "ISOLATED"],
        null_pos_list=[(1, 4)])

    result = insert_nulls(burst_list, identify_nulls(burst_list))

    assert [b.null_burst for b in result] == [
        False, True, True, False]
    assert [b.duration for b in result] == [2, 2, 2, 2]
    assert [b.start_time.absolute_counter for b in result] == [
        0, 2, 4, 6]

    # 3. Leading and trailing null subslots with a fullslot
    # null burst between them
    burst_list = build_ul_test_burst_block_list(
        ["SSN1", "SSN2"],
        null_pos_list=[(1, 4)])

    result = insert_nulls(burst_list, identify_nulls(burst_list))

    assert [b.null_burst for b in result] == [
        False, True, True, True, False]
    assert [b.duration for b in result] == [1, 1, 2, 1, 1]
    assert [b.start_time.absolute_counter for b in result] == [
        0, 1, 2, 4, 5]

    # 4. Multiple null periods from subslot/direct null including a leading null period
    burst_list = build_ul_test_burst_block_list(
        ["SSN2", "SSN2", "ISOLATED"],
        null_pos_list=[(2, 2)])

    result = insert_nulls(
        burst_list,
        identify_nulls(burst_list, previous_burst_end_time=TDMATime())
    )

    assert [b.null_burst for b in result] == [
        True, False, True, False, True, False]
    assert [b.duration for b in result] == [1, 1, 1, 1, 2, 2]
    assert [b.start_time.absolute_counter for b in result] == [
        0, 1, 2, 3, 4, 6]

    # Verify time contiguity
    for index in range(1, len(result)):
        assert result[index-1].end_time == result[index].start_time

    # Verify original BurstBlock references are preserved
    active_bursts = [burst for burst in result if not burst.null_burst]

    assert len(active_bursts) == len(burst_list)

    for index in range(len(burst_list)):
        assert active_bursts[index] is burst_list[index]

    # Verify generated null burst important settings match that of the generated original burst list
    for burst in result:
        if burst.null_burst:
            assert burst.stream_position == sp.ISOLATED_BURST
            assert burst.burst.rf_carrier is burst_list[0].burst.rf_carrier
            assert burst.burst.link_direction == burst_list[0].burst.link_direction
            assert not burst.has_samples


def test_find_analog_digital_processing_segments_in_burst_list():
    get_segments = tetraStream.find_analog_digital_processing_segments_in_burst_list
    
    # 1. Test that single block and single block with lookahead works correctly
    # 1.a Isolated single block
    bursts = build_ul_test_burst_block_list(["ISOLATED"])
    results = get_segments(bursts[:], True, False, None)
    assert results[0] == [(0,0, True, True)]
    assert results[1] == [(0,0, False, True)]

    # 1.b Isolated block with lookahead
    bursts = build_ul_test_burst_block_list(["ISOLATED", "ISOLATED"])
    results = get_segments(bursts[:1], True, False, bursts[1])
    assert results[0] == [(0,0, True, True)]
    assert results[1] == [(0,0, False, False)]

    # 1.c Continuous block with lookahead
    bursts = build_ul_test_burst_block_list(["MIDDLE", "MIDDLE"])
    results = get_segments(bursts[:1], False, False, bursts[1])
    assert results[0] == [(0,0, False, False)]
    assert results[1] == [(0,0, False, False)]

    # 1.c Continuous block with lookahead that is isolated
    bursts = build_ul_test_burst_block_list(["END", "START"])
    results = get_segments(bursts[:1], False, False, bursts[1])
    assert results[0] == [(0,0, False, True)]
    assert results[1] == [(0,0, False, False)]

    # 2. Test prepend null detection works
    bursts, _, lookahead = build_ul_burst_block_list_with_nulls_inserted(["ISOLATED"], null_pos_list=[(0, 2)])
    results = get_segments(bursts, False, False, lookahead)
    assert results[0] == [(1, 1, True, True)]
    assert results[1] == [(1, 1, True, True)]

    # 3. Test prepend flag sets correctly
    bursts, _, lookahead = build_ul_burst_block_list_with_nulls_inserted(["MIDDLE", "END", "ISOLATED", "ISOLATED"],
                                                                        null_pos_list=[(3, 2)])
    results = get_segments(bursts, False, False, lookahead)
    assert results[0] == [(0, 1, False, True), (2, 2, True, True), (4, 4, True, True)]
    assert results[1] == [(0, 2, False, True), (4, 4, True, True)]

    # 4. Test postpend flag detection works correctly
    # 4.a Continuous terminal segment with continuous lookahead
    bursts, _, lookahead = build_ul_burst_block_list_with_nulls_inserted(["ISOLATED", "START", "MIDDLE", "END"],
                                                                         null_pos_list=[(1, 2)],
                                                                         last_burst_is_lookahead=True)
    results = get_segments(bursts, False, True, lookahead)
    assert results[0] == [(0, 0, False, True), (2, 3, True, False)]
    assert results[1] == [(0, 0, True, True), (2, 3, True, False)]

    # 4.b Terminated digital segment with analog lookahead
    bursts, _, lookahead = build_ul_burst_block_list_with_nulls_inserted(["ISOLATED", "START", "END", "ISOLATED"],
                                                                         null_pos_list=[(1, 2)],
                                                                         last_burst_is_lookahead=True)
    results = get_segments(bursts, False, True, lookahead)
    assert results[0] == [(0, 0, False, True), (2, 3, True, True)]
    assert results[1] == [(0, 0, True, True), (2, 3, True, False)]

    # 5. Test that null subslot and nulls dont affect segment detection
    # lookahead is none because of temporal gap
    bursts, _, lookahead = build_ul_burst_block_list_with_nulls_inserted(["ISOLATED", "SSN2", "ISOLATED", "ISOLATED"],
                                                                         null_pos_list=[(3, 4)])
    results = get_segments(bursts, False, True, lookahead)
    assert lookahead is None
    assert results[0] == [(0, 0, False, True), (2, 2, True, True), (3, 3, True, True), (6, 6, True, True)]
    assert results[1] == [(0, 0, True, True), (2, 3, True, True), (6, 6, True, True)]

    # 6. Test analog segments that are split into digital segments
    bursts, _, lookahead = build_ul_burst_block_list_with_nulls_inserted(["START", "MIDDLE", "END", "ISOLATED",
                                                                          "SSN1", "SSN2", "START", "END"])
    results = get_segments(bursts, True, False, lookahead)
    assert results[0] == [(0, 2, True, True), (3, 3, True, True),
                          (4, 4, True, True), (5, 5, True, True),
                          (6, 7, True, True)]
    assert results[1] == [(0, 7, False, True)]