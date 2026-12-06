"""Run under HalfCpu with the path to a built Windows .clap, not an installed copy.

This stdlib-only CLAP host tests a fresh instance with no UI, state, or preview.
It is not a DAW integration test and is intentionally not auto-discovered.
"""

import argparse
import ctypes as C
from pathlib import Path
import sys


# CLAP 1.x ABI, from the pinned clap-libs/clap/include/clap headers.
# CLAP_ABI is __cdecl on Windows; use native struct alignment, not _pack_.
ABI = C.CFUNCTYPE
Ptr = C.POINTER
U32 = C.c_uint32
Bool = C.c_bool
VoidPtr = C.c_void_p
String = C.c_char_p
INVALID_ID = 0xFFFFFFFF
PLUGIN_ID = b"com.lilgrassblock.sounddetox"
BLOCK_SIZES = (1, 17, 128, 511, 64, 1024, 33, 2048)


class Version(C.Structure):
    _fields_ = [("major", U32), ("minor", U32), ("revision", U32)]


class Entry(C.Structure):
    _fields_ = [
        ("clap_version", Version),
        ("init", ABI(Bool, String)),
        ("deinit", ABI(None)),
        ("get_factory", ABI(VoidPtr, String)),
    ]


class Descriptor(C.Structure):
    _fields_ = [("clap_version", Version)] + [
        (name, String) for name in (
            "id", "name", "vendor", "url", "manual_url", "support_url", "version", "description"
        )
    ] + [("features", Ptr(String))]


class Host(C.Structure):
    pass


HostCall = ABI(None, Ptr(Host))
HostExtension = ABI(VoidPtr, Ptr(Host), String)
Host._fields_ = [
    ("clap_version", Version),
    ("host_data", VoidPtr),
    ("name", String),
    ("vendor", String),
    ("url", String),
    ("version", String),
    ("get_extension", HostExtension),
    ("request_restart", HostCall),
    ("request_process", HostCall),
    ("request_callback", HostCall),
]


class InputEvents(C.Structure):
    pass


class OutputEvents(C.Structure):
    pass


# Event headers are opaque: the host supplies an empty list and accepts no events.
EventCount = ABI(U32, Ptr(InputEvents))
EventGet = ABI(VoidPtr, Ptr(InputEvents), U32)
EventPush = ABI(Bool, Ptr(OutputEvents), VoidPtr)
InputEvents._fields_ = [("ctx", VoidPtr), ("size", EventCount), ("get", EventGet)]
OutputEvents._fields_ = [("ctx", VoidPtr), ("try_push", EventPush)]


class AudioBuffer(C.Structure):
    _fields_ = [
        ("data32", Ptr(Ptr(C.c_float))),
        ("data64", Ptr(Ptr(C.c_double))),
        ("channel_count", U32),
        ("latency", U32),
        ("constant_mask", C.c_uint64),
    ]


class Process(C.Structure):
    _fields_ = [
        ("steady_time", C.c_int64),
        ("frames_count", U32),
        ("transport", VoidPtr),
        ("audio_inputs", Ptr(AudioBuffer)),
        ("audio_outputs", Ptr(AudioBuffer)),
        ("audio_inputs_count", U32),
        ("audio_outputs_count", U32),
        ("in_events", Ptr(InputEvents)),
        ("out_events", Ptr(OutputEvents)),
    ]


class Plugin(C.Structure):
    pass


PluginPtr = Ptr(Plugin)
PluginCall = ABI(None, PluginPtr)
Plugin._fields_ = [
    ("desc", Ptr(Descriptor)),
    ("plugin_data", VoidPtr),
    ("init", ABI(Bool, PluginPtr)),
    ("destroy", PluginCall),
    ("activate", ABI(Bool, PluginPtr, C.c_double, U32, U32)),
    ("deactivate", PluginCall),
    ("start_processing", ABI(Bool, PluginPtr)),
    ("stop_processing", PluginCall),
    ("reset", PluginCall),
    ("process", ABI(C.c_int32, PluginPtr, Ptr(Process))),
    ("get_extension", ABI(VoidPtr, PluginPtr, String)),
    ("on_main_thread", PluginCall),
]


class Factory(C.Structure):
    pass


Factory._fields_ = [
    ("get_plugin_count", ABI(U32, Ptr(Factory))),
    ("get_plugin_descriptor", ABI(Ptr(Descriptor), Ptr(Factory), U32)),
    ("create_plugin", ABI(PluginPtr, Ptr(Factory), Ptr(Host), String)),
]


class PortInfo(C.Structure):
    _fields_ = [
        ("id", U32),
        ("name", C.c_char * 256),
        ("flags", U32),
        ("channel_count", U32),
        ("port_type", String),
        ("in_place_pair", U32),
    ]


class AudioPorts(C.Structure):
    _fields_ = [
        ("count", ABI(U32, PluginPtr, Bool)),
        ("get", ABI(Bool, PluginPtr, U32, Bool, Ptr(PortInfo))),
    ]


class Latency(C.Structure):
    _fields_ = [("get", ABI(U32, PluginPtr))]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_ports(plugin):
    address = plugin.contents.get_extension(plugin, b"clap.audio-ports")
    require(address, "missing clap.audio-ports extension")
    ports = AudioPorts.from_address(address)
    infos = []
    for is_input, label in ((True, "input"), (False, "output")):
        count = ports.count(plugin, is_input)
        require(count == 1, f"expected one audio {label}, got {count}")
        info = PortInfo()
        require(ports.get(plugin, 0, is_input, C.byref(info)), f"cannot read {label} port")
        require(info.channel_count == 2 and info.port_type == b"stereo" and info.flags & 1,
                f"expected main stereo {label}, got {info.channel_count} channels, "
                f"type={info.port_type!r}, flags={info.flags:#x}")
        infos.append(info)
    input_port, output_port = infos
    if input_port.in_place_pair == output_port.in_place_pair == INVALID_ID:
        return False
    require(input_port.in_place_pair == output_port.id and output_port.in_place_pair == input_port.id,
            "invalid in-place port pairing")
    return True


def check_samples(channels, expected, context):
    for channel, (actual, original) in enumerate(zip(channels, expected)):
        # Compare float32 bits, including signed zeros, and report the first difference.
        actual_bits, original_bits = bytes(actual), bytes(original)
        if actual_bits != original_bits:
            for i, value in enumerate(actual):
                offset = 4 * i
                if actual_bits[offset:offset + 4] != original_bits[offset:offset + 4]:
                    raise RuntimeError(f"{context}: channel {channel}, frame {i}: "
                                       f"expected {original[i]!r}, got {value!r}")


def check_audio(plugin, supports_in_place, service_callback):
    in_events = InputEvents(None, EventCount(lambda _: 0), EventGet(lambda *_: None))
    out_events = OutputEvents(None, EventPush(lambda *_: False))
    stereo_pointers = Ptr(C.c_float) * 2
    time = 0
    # CLAP lets this serial host use its main OS thread for symbolic audio calls.
    require(plugin.contents.start_processing(plugin), "start_processing failed")
    try:
        for in_place in (False, True) if supports_in_place else (False,):
            mode = "in-place" if in_place else "out-of-place"
            for frames in BLOCK_SIZES:
                samples = C.c_float * frames
                expected = (
                    samples(*(((31 * (time + i) + 7) % 257 - 128) / 256 for i in range(frames))),
                    samples(*(((53 * (time + i) + 29) % 251 - 125) / 512 for i in range(frames))),
                )
                inputs = tuple(samples.from_buffer_copy(channel) for channel in expected)
                outputs = inputs if in_place else (samples(*([float("nan")] * frames)),
                                                   samples(*([float("nan")] * frames)))
                input_pointers = stereo_pointers(*inputs)
                output_pointers = input_pointers if in_place else stereo_pointers(*outputs)
                audio_in = AudioBuffer(input_pointers, None, 2, 0, 0)
                audio_out = AudioBuffer(output_pointers, None, 2, 0, 0)
                block = Process(time, frames, None, C.pointer(audio_in), C.pointer(audio_out),
                                1, 1, C.pointer(in_events), C.pointer(out_events))
                context = f"{mode}, {frames} frames at sample {time}"
                status = plugin.contents.process(plugin, C.byref(block))
                require(1 <= status <= 4, f"{context}: process failed (status {status})")
                check_samples(outputs, expected, context)
                if not in_place:
                    check_samples(inputs, expected, f"{context}: input modified")
                service_callback()
                time += frames
    finally:
        plugin.contents.stop_processing(plugin)


def check_plugin(factory):
    callback_pending = False

    @HostCall
    def request_callback(_):
        nonlocal callback_pending
        callback_pending = True

    def service_callback():
        nonlocal callback_pending
        if callback_pending:
            callback_pending = False
            plugin.contents.on_main_thread(plugin)

    # Processing is already driven by the host; no restart policy or optional host extensions.
    noop = HostCall(lambda _: None)
    host = Host(Version(1, 2, 10), None, b"Sound Detox runtime regression", b"", b"", b"1",
                HostExtension(lambda *_: None), noop, noop, request_callback)
    plugin = factory.contents.create_plugin(factory, C.byref(host), PLUGIN_ID)
    require(plugin, "create_plugin failed")
    try:
        require(plugin.contents.init(plugin), "plugin init failed")
        service_callback()
        require(plugin.contents.desc and plugin.contents.desc.contents.id == PLUGIN_ID,
                "instance descriptor has wrong plugin ID")
        in_place = check_ports(plugin)
        require(plugin.contents.activate(plugin, 48000.0, min(BLOCK_SIZES), max(BLOCK_SIZES)),
                "activate failed (48 kHz)")
        try:
            latency_addr = plugin.contents.get_extension(plugin, b"clap.latency")
            if latency_addr:
                latency = Latency.from_address(latency_addr).get(plugin)
                require(latency == 0, f"expected zero latency, got {latency} samples")
            service_callback()
            check_audio(plugin, in_place, service_callback)
            service_callback()
        finally:
            plugin.contents.deactivate(plugin)
    finally:
        plugin.contents.destroy(plugin)
    return in_place, bool(latency_addr)


def run(path):
    dll = C.CDLL(str(path))
    entry = Entry.in_dll(dll, "clap_entry")
    require(entry.clap_version.major == 1, f"unsupported CLAP ABI major {entry.clap_version.major}")
    require(entry.init(str(path).encode("utf-8")), "clap_entry.init failed")
    try:
        factory = C.cast(entry.get_factory(b"clap.plugin-factory"), Ptr(Factory))
        require(factory, "missing CLAP plugin factory")
        count = factory.contents.get_plugin_count(factory)
        require(count == 1, f"expected one plugin descriptor, got {count}")
        desc_ptr = factory.contents.get_plugin_descriptor(factory, 0)
        require(desc_ptr, "missing plugin descriptor")
        desc = desc_ptr.contents
        require(desc.clap_version.major == 1, "unsupported descriptor CLAP ABI")
        require(desc.id == PLUGIN_ID, f"unexpected plugin ID: {desc.id!r}")
        require(desc.features, "missing CLAP descriptor features")
        for index in range(64):
            if desc.features[index] == b"audio-effect":
                break
            require(desc.features[index] is not None, "missing CLAP audio-effect feature")
        else:
            raise RuntimeError("missing CLAP audio-effect feature (checked first 64 entries)")
        return check_plugin(factory)
    finally:
        entry.deinit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path, help="explicit path to the freshly built .clap file")
    args = parser.parse_args()
    if sys.platform != "win32" or C.sizeof(VoidPtr) != 8:
        parser.error("requires 64-bit Windows Python")
    path = args.artifact.resolve()
    if path.suffix.lower() != ".clap" or not path.is_file():
        parser.error(f"not a .clap file: {path}")
    try:
        in_place, has_latency = run(path)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"FAIL: {path}: {exc}", file=sys.stderr)
        return 1
    modes = "out-of-place and in-place" if in_place else "out-of-place (in-place not advertised)"
    latency = "0 samples latency" if has_latency else "latency extension not provided"
    print(f"PASS: {path}\n{PLUGIN_ID.decode()}: stereo dry audio bit-identical, "
          f"{modes}, {latency}; block sizes: {BLOCK_SIZES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
