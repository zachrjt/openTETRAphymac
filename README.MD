# Overview
This repository contains the hardware and software components of the openTETRAphymac TETRA V1.0 V+D MS project. The goal of this project is to implement a TETRA V1.0 V+D compliant Mobile Station (MS) from the ground with hardware designed for the 23cm (1.24-1.3 GHz) amatuer band. The implementation of software and hardware in this project is being completed such that the MS specifications and requirements laid out in the TETRA V1.0 V+D standard series are met, however, this project does not claim to be *actually compliant* with the ETSI TETRA standard, in that is it not officially verified or sanctioned.

# Current State
The current intermediate goal of this project is to complete the majority of the python simulation system contained within `/software` directory for TETRA 1.0 V+D. Currently this portion is 7.5 KLOC is size, the simulation has implemented all modulation and encoding functions, as well as the majority of the transmit section and channel modelling. What currently remains incomplete, is the receiver dsp design and python implementation, and EVM verification of the transmitter output. The major points of the software simulator are detailed below:

1. Logical and burst layer data to design and verify FPGA digital blocks _(COMPLETE)_
2. RF Burst waveforms to support Rx and TX IF AGC/ALC design work including in generating and reading I/Q files _(COMPLETE)_
3. Channel simulation capabilitiy including arbitrary delay-gain tap models _(COMPLETE)_
4. Simulating of Tx RF impairments on noise, adjacent channel leakage ratio, residual carrier, EVM, wideband noise, and spurious signals as measured by ideal test receiver _(in progress)_
4. Reciever baseband processing design work, adjacent channel rejection, burst detection, timing and frequency synchronization, M-symbol differential symbol detection, matched sampling _(in progress)_

As the software is complete in meeting #1 and #2, below is a comparison measurement of the a tx uplink traffic burst waveform, which was transmitted by a PlutoSDR and measured zero-span by a spectrum analyzer:

![Earl measurement of transmited IQ burst, note that the waveform did contain an error as the group delay was not fully compensated leading to a plateau at the start](./hardware/design/images/tch_4_8_ul_burst_measurement.png)

The following **Software** and **Hardware** sections better detail the current work planned and under progress for the project.

## Software
The development of a python TETRA V1.0 emulator is nearing completion with only the receiver side remaining as a completely unimplemented block. The following has been accomplished:
1. Complete Lower MAC layer implementation
2. Complete TDMA burst construction and validation, simulation of ideal and real quantized transmitters with impairments: bb dsp quantization; DAC INL/DNL and channel gain/offset errors; quadrature mixer I, Q gain, offset error, CFO, carrier leakage, quadrature phase error, and **arbitrary** phase noise mask simulation, and AWGN.
3. Ability to save and read binary `.iq` files to replay on an SDR
4. Block-based streaming simulation architecture, that allows for infinite simulations by implementing a burst block sized processing of transmitter, channel impairments, and receiver, using "lookahead" samples from subsequent blocks non-causaly to enable simulation of both non-continuous and continuous TDMA bursts.
5. Multi-tap delay-gain tap channel simulation per TETRA standard with LOS, Rice, and Rayleigh power fading simulations (via sum of sinusoids), as well as arbitrary delay filtering.

### Short Term Software Goals
1. Transmitter EVM validation via reference reciever
2. Receiver baseband DSP design: burst detection and timing synchronization, frequency synchronization, digital agc _(in progress)_
3. Transmitter single-sideband test signal calibration loop of quadrature mixer for I,Q gain, offset errors, and carrier leakage and quadrature error
4. Channel Simulation `PropagationModel` and `ChannelSimulator` finalization to include adjacent channel CW and TETRA interferers for receiver simulation _(in progress)_

## Hardware
System level RF design of the Rx and Tx sides of the RF hardware is mostly complete in terms of having an initial complete RF block diagram. Currently only a Rx levels analysis against the TETRA standard is complete with the selected components:

![alpha revision hardware system block diagram](./hardware/design/rf_block_diagram.svg)

### Short Term Hardware Goals

1. Complete Rx and Tx RF Block Diagram and Rx Levels Analysis _(COMPLETE)_
2. Complete Tx Levels analysis, and include levels analysis with this repo. _(in progress)_
3. Complete frequency synthesis and distrubtion design for RF/IF Rx and Tx, as well as FPGA and ADC/DAC clocking.
4. Design an RF test board to test strip line and grounded coplanar waveguide impedance and SMA transition for PCB stackup.