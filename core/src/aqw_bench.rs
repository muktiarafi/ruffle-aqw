//! AQW build: an offline load benchmark (a test, run on demand).
//!
//! Loads real AQW files from `AQW_CORPUS` (a folder, searched for .swf files) into one player
//! the way the game loads gear: each through AS3's `Loader.loadBytes`, the loader added to the
//! stage so the loaded movie runs its first frames, `AQW_REPEAT` times over (default 3, as
//! several players wear the same item). Then reports the heap the loads left (every Rust
//! allocation is counted), the time they took and the shapes shared. The same files in the
//! same order every run, without a login or a server: before/after comparisons are exact.
//!
//! `AQW_CORPUS=<folder> cargo test --release --locked -p ruffle_core aqw_load_bench -- --ignored --nocapture`

use crate::aqw_shop::*;
use crate::avm2::bytearray::ByteArrayStorage;
use crate::avm2::object::ByteArrayObject;
use crate::avm2::{Activation, FunctionArgs, Value};
use crate::display_object::TDisplayObject;
use crate::player::PlayerBuilder;
use crate::string::AvmString;
use crate::tag_utils::SwfMovieData;
use ruffle_common::duration::FloatDuration;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::Instant;

/// Bytes allocated and not freed, by the whole test binary.
static HEAP: AtomicI64 = AtomicI64::new(0);

struct Counting;

// SAFETY: forwards to the system allocator, only counting.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            HEAP.fetch_add(layout.size() as i64, Ordering::Relaxed);
            census::on_alloc(ptr, layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            HEAP.fetch_add(layout.size() as i64, Ordering::Relaxed);
            census::on_alloc(ptr, layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        census::on_free(ptr);
        unsafe { System.dealloc(ptr, layout) };
        HEAP.fetch_sub(layout.size() as i64, Ordering::Relaxed);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        census::on_free(ptr);
        let new = unsafe { System.realloc(ptr, layout, new_size) };
        if !new.is_null() {
            HEAP.fetch_add(new_size as i64 - layout.size() as i64, Ordering::Relaxed);
            census::on_alloc(new, new_size);
        }
        new
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// `AQW_CENSUS=1`: what holds the heap the loads left, by call stack. A sample: one allocation
/// for every `STEP` bytes allocated, counted as that many bytes, with its call stack, until
/// it is freed; `report` adds the live ones up by the function that asked and by stack (names
/// from the test binary's .pdb). Windows only.
#[cfg(windows)]
mod census {
    use std::cell::Cell;
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    const DEPTH: usize = 30;
    const STEP: usize = 1024;
    type Stack = [usize; DEPTH];

    pub static ENABLED: AtomicBool = AtomicBool::new(false);
    static ALLOCATED: AtomicUsize = AtomicUsize::new(0);
    static LIVE: Mutex<Option<HashMap<usize, (usize, Stack)>>> = Mutex::new(None);

    thread_local! {
        /// Set while this thread is inside the census: its own allocations are not sampled.
        static BUSY: Cell<bool> = const { Cell::new(false) };
    }

    #[repr(C)]
    struct SymbolInfo {
        size_of_struct: u32,
        type_index: u32,
        reserved: [u64; 2],
        index: u32,
        size: u32,
        mod_base: u64,
        flags: u32,
        value: u64,
        address: u64,
        register: u32,
        scope: u32,
        tag: u32,
        name_len: u32,
        max_name_len: u32,
        name: [u8; 4],
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn RtlCaptureStackBackTrace(
            skip: u32,
            capture: u32,
            trace: *mut *mut c_void,
            hash: *mut u32,
        ) -> u16;
        fn GetCurrentProcess() -> *mut c_void;
    }

    #[link(name = "dbghelp", kind = "raw-dylib")]
    unsafe extern "system" {
        fn SymSetOptions(options: u32) -> u32;
        fn SymInitialize(process: *mut c_void, search_path: *const u8, invade: i32) -> i32;
        fn SymFromAddr(
            process: *mut c_void,
            address: u64,
            displacement: *mut u64,
            symbol: *mut SymbolInfo,
        ) -> i32;
    }

    pub fn start() {
        BUSY.with(|busy| busy.set(true));
        *LIVE.lock().expect("census") = Some(HashMap::new());
        BUSY.with(|busy| busy.set(false));
        ENABLED.store(true, Ordering::Release);
    }

    #[inline]
    pub fn on_alloc(ptr: *mut u8, size: usize) {
        if !ENABLED.load(Ordering::Relaxed) {
            return;
        }
        let before = ALLOCATED.fetch_add(size, Ordering::Relaxed);
        let steps = (before + size) / STEP - before / STEP;
        if steps == 0 || BUSY.try_with(|busy| busy.replace(true)).unwrap_or(true) {
            return;
        }
        let mut stack: Stack = [0; DEPTH];
        // SAFETY: `stack` has room for `DEPTH` pointers.
        unsafe {
            RtlCaptureStackBackTrace(
                2,
                DEPTH as u32,
                stack.as_mut_ptr() as *mut *mut c_void,
                std::ptr::null_mut(),
            );
        }
        if let Ok(mut live) = LIVE.lock()
            && let Some(live) = live.as_mut()
        {
            live.insert(ptr as usize, (steps * STEP, stack));
        }
        let _ = BUSY.try_with(|busy| busy.set(false));
    }

    #[inline]
    pub fn on_free(ptr: *mut u8) {
        if !ENABLED.load(Ordering::Relaxed)
            || BUSY.try_with(|busy| busy.replace(true)).unwrap_or(true)
        {
            return;
        }
        if let Ok(mut live) = LIVE.lock()
            && let Some(live) = live.as_mut()
        {
            live.remove(&(ptr as usize));
        }
        let _ = BUSY.try_with(|busy| busy.set(false));
    }

    /// Frames that only pass an allocation on: the caller is what asked for the memory.
    fn passes_on(name: &str) -> bool {
        const WRAPPERS: [&str; 22] = [
            "alloc::",
            "core::",
            "std::",
            "hashbrown::",
            "indexmap::",
            "smallvec::",
            "gc_arena::",
            "bytemuck",
            "__rust",
            "__rdl",
            "__rg_",
            "aqw_bench",
            "RawVec",
            "impl$",
            "enum2$",
            "tuple$",
            "fnv::",
            "slotmap::",
            "ruffle_wstr::",
            "ruffle_core::string::",
            "ruffle_core::avm2::object::script_object::",
            "?",
        ];
        std::env::var_os("AQW_CENSUS_RAW").is_none()
            && WRAPPERS.iter().any(|wrapper| name.starts_with(wrapper))
    }

    /// Names functions by an address in them (one after a call).
    pub(super) fn namer() -> impl FnMut(usize) -> String {
        // SAFETY: plain calls into dbghelp with this process's pseudo-handle.
        // (The test binary names its .pdb without a folder: dbghelp is told where it is.)
        let folder = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(|dir| dir.display().to_string()))
            .unwrap_or_default();
        let folder = std::ffi::CString::new(folder).unwrap_or_default();
        let process = unsafe {
            SymSetOptions(0x2);
            let process = GetCurrentProcess();
            let ok = SymInitialize(process, folder.as_ptr() as *const u8, 1);
            if ok == 0 {
                println!("  census: SymInitialize failed");
            }
            process
        };
        let mut names: HashMap<usize, String> = HashMap::new();
        move |addr: usize| -> String {
            names
                .entry(addr)
                .or_insert_with(|| {
                    let mut buffer = vec![0u64; (size_of::<SymbolInfo>() + 1024) / 8];
                    let symbol = buffer.as_mut_ptr() as *mut SymbolInfo;
                    let mut displacement = 0u64;
                    // SAFETY: the buffer holds a `SymbolInfo` and 1000 more bytes for the name.
                    unsafe {
                        (*symbol).size_of_struct = 88;
                        (*symbol).max_name_len = 1000;
                        if SymFromAddr(process, addr as u64 - 1, &mut displacement, symbol) == 0 {
                            return format!("?{addr:x}");
                        }
                        let name = std::slice::from_raw_parts(
                            (symbol as *const u8).add(84),
                            (*symbol).name_len.min(1000) as usize,
                        );
                        let name = String::from_utf8_lossy(name).into_owned();
                        match name.rfind("::h") {
                            Some(at) if name.len() - at == 19 => name[..at].to_owned(),
                            _ => name,
                        }
                    }
                })
                .clone()
        }
    }

    pub fn report(loads: usize) {
        ENABLED.store(false, Ordering::Release);
        BUSY.with(|busy| busy.set(true));
        let live = LIVE.lock().expect("census").take().unwrap_or_default();
        let mut name_of = namer();

        let mut by_stack: HashMap<Stack, usize> = HashMap::new();
        let mut total = 0usize;
        for (bytes, stack) in live.values() {
            *by_stack.entry(*stack).or_default() += *bytes;
            total += *bytes;
        }
        let mut by_site: HashMap<String, usize> = HashMap::new();
        let mut by_area: HashMap<String, usize> = HashMap::new();
        let mut stacks: Vec<(usize, Vec<String>)> = Vec::new();
        for (stack, bytes) in &by_stack {
            let named: Vec<String> = stack
                .iter()
                .take_while(|addr| **addr != 0)
                .map(|addr| name_of(*addr))
                .filter(|name| !passes_on(name))
                .collect();
            let site = named
                .first()
                .cloned()
                .unwrap_or_else(|| "(unknown)".to_owned());
            let area = site.split("::").take(3).collect::<Vec<_>>().join("::");
            *by_site.entry(site).or_default() += *bytes;
            *by_area.entry(area).or_default() += *bytes;
            stacks.push((*bytes, named));
        }
        let mb = |bytes: usize| bytes as f64 / (1024.0 * 1024.0);
        let per_load = |bytes: usize| bytes as f64 / 1024.0 / loads.max(1) as f64;
        println!(
            "  census: {:.1} MB alive in {} sampled allocations ({} stacks), {:.1} KB a load",
            mb(total),
            live.len(),
            by_stack.len(),
            per_load(total)
        );
        let mut areas: Vec<_> = by_area.into_iter().collect();
        areas.sort_by(|a, b| b.1.cmp(&a.1));
        println!("  census, by area:");
        for (area, bytes) in areas.iter().take(30) {
            println!(
                "    {:7.1} MB {:5.1}% {:6.1} KB/load  {area}",
                mb(*bytes),
                *bytes as f64 * 100.0 / total.max(1) as f64,
                per_load(*bytes)
            );
        }
        let mut sites: Vec<_> = by_site.into_iter().collect();
        sites.sort_by(|a, b| b.1.cmp(&a.1));
        println!("  census, by the function that asked:");
        for (site, bytes) in sites.iter().take(60) {
            println!(
                "    {:7.1} MB {:5.1}% {:6.1} KB/load  {site}",
                mb(*bytes),
                *bytes as f64 * 100.0 / total.max(1) as f64,
                per_load(*bytes)
            );
        }
        stacks.sort_by(|a, b| b.0.cmp(&a.0));
        println!("  census, the biggest stacks:");
        for (bytes, named) in stacks.iter().take(40) {
            println!(
                "    {:7.1} MB {:5.1}%  {}",
                mb(*bytes),
                *bytes as f64 * 100.0 / total.max(1) as f64,
                named
                    .iter()
                    .take(7)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" < ")
            );
        }
        BUSY.with(|busy| busy.set(false));
    }
}

/// `AQW_SAMPLE=1`: which native functions the clicks are spent in, by looking at the thread's
/// stack about once a millisecond.
#[cfg(all(windows, target_arch = "x86_64"))]
mod cpu {
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};

    const DEPTH: usize = 96;
    static ON: AtomicBool = AtomicBool::new(false);
    static SAMPLES: Mutex<Vec<Vec<usize>>> = Mutex::new(Vec::new());

    #[repr(C, align(16))]
    struct Context([u8; 1232]);

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadId() -> u32;
        fn OpenThread(access: u32, inherit: i32, id: u32) -> *mut c_void;
        fn SuspendThread(thread: *mut c_void) -> u32;
        fn ResumeThread(thread: *mut c_void) -> u32;
        fn GetThreadContext(thread: *mut c_void, context: *mut Context) -> i32;
        fn RtlLookupFunctionEntry(pc: u64, base: *mut u64, history: *mut c_void) -> *mut c_void;
        fn RtlVirtualUnwind(
            kind: u32,
            base: u64,
            pc: u64,
            function: *mut c_void,
            context: *mut Context,
            handler_data: *mut *mut c_void,
            frame: *mut u64,
            pointers: *mut c_void,
        ) -> *mut c_void;
    }

    impl Context {
        fn read(&self, at: usize) -> u64 {
            u64::from_ne_bytes(self.0[at..at + 8].try_into().expect("8 bytes"))
        }
        fn write(&mut self, at: usize, value: u64) {
            self.0[at..at + 8].copy_from_slice(&value.to_ne_bytes());
        }
    }
    const RSP: usize = 0x98;
    const RIP: usize = 0xf8;

    /// Watches the calling thread from now on.
    pub fn watch() {
        if std::env::var_os("AQW_SAMPLE").is_none() {
            return;
        }
        // SAFETY: plain calls; the handle stays open for the life of the process.
        let thread =
            unsafe { OpenThread(0x0002 | 0x0008 | 0x0040, 0, GetCurrentThreadId()) } as usize;
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(std::time::Duration::from_micros(500));
                if !ON.load(Ordering::Acquire) {
                    continue;
                }
                let mut stack = [0usize; DEPTH];
                let mut depth = 0;
                // SAFETY: the thread is stopped while its stack is walked, and nothing here
                // allocates until it runs again.
                unsafe {
                    let thread = thread as *mut c_void;
                    if SuspendThread(thread) == u32::MAX {
                        continue;
                    }
                    let mut context = Context([0; 1232]);
                    context.0[0x30..0x34].copy_from_slice(&0x0010_000b_u32.to_ne_bytes());
                    if GetThreadContext(thread, &mut context) != 0 {
                        while depth < DEPTH {
                            let pc = context.read(RIP);
                            if pc == 0 {
                                break;
                            }
                            stack[depth] = pc as usize;
                            depth += 1;
                            let mut base = 0;
                            let function =
                                RtlLookupFunctionEntry(pc, &mut base, std::ptr::null_mut());
                            if function.is_null() {
                                let rsp = context.read(RSP);
                                context.write(RIP, *(rsp as *const u64));
                                context.write(RSP, rsp + 8);
                                continue;
                            }
                            let (mut data, mut frame) = (std::ptr::null_mut(), 0);
                            RtlVirtualUnwind(
                                0,
                                base,
                                pc,
                                function,
                                &mut context,
                                &mut data,
                                &mut frame,
                                std::ptr::null_mut(),
                            );
                        }
                    }
                    ResumeThread(thread);
                }
                SAMPLES
                    .lock()
                    .expect("samples")
                    .push(stack[..depth].to_vec());
            }
        });
    }

    pub fn on(on: bool) {
        ON.store(on, Ordering::Release);
    }

    pub fn report() {
        on(false);
        let samples = std::mem::take(&mut *SAMPLES.lock().expect("samples"));
        if samples.is_empty() {
            return;
        }
        let mut name_of = super::census::namer();
        let (mut own, mut whole) = (
            HashMap::<String, usize>::new(),
            HashMap::<String, usize>::new(),
        );
        for stack in &samples {
            let names: Vec<String> = stack
                .iter()
                .enumerate()
                .map(|(i, pc)| name_of(pc + usize::from(i == 0)))
                .collect();
            if let Some(name) = names.first() {
                *own.entry(name.clone()).or_default() += 1;
            }
            let once: std::collections::HashSet<_> = names.into_iter().collect();
            for name in once {
                *whole.entry(name).or_default() += 1;
            }
        }
        for (title, counts) in [("own", own), ("whole", whole)] {
            let mut counts: Vec<_> = counts.into_iter().collect();
            counts.sort_by(|a, b| b.1.cmp(&a.1));
            println!("  cpu by {title} time ({} samples):", samples.len());
            for (name, count) in counts.iter().take(130) {
                println!(
                    "    cpu {title} {:5.1}%  {name}",
                    *count as f64 * 100.0 / samples.len() as f64
                );
            }
        }
    }
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
mod cpu {
    pub fn watch() {}
    pub fn on(_: bool) {}
    pub fn report() {}
}

#[cfg(not(windows))]
mod census {
    pub fn start() {}
    pub fn on_alloc(_: *mut u8, _: usize) {}
    pub fn on_free(_: *mut u8) {}
    pub fn report(_: usize) {}
}

const MB: f64 = 1024.0 * 1024.0;

fn heap() -> i64 {
    HEAP.load(Ordering::Relaxed)
}

/// Every .swf file under `dir`, sorted (the same order every run).
fn swf_files(dir: &std::path::Path, files: &mut Vec<std::path::PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            swf_files(&path, files);
        } else if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("swf"))
        {
            files.push(path);
        }
    }
}

/// A one-frame AS3 movie to be the root (the game's own client is the root in AQW).
pub(crate) fn root_movie() -> SwfMovieData {
    let header = swf::Header {
        compression: swf::Compression::None,
        version: 32,
        stage_size: swf::Rectangle {
            x_min: swf::Twips::ZERO,
            x_max: swf::Twips::from_pixels(960.0),
            y_min: swf::Twips::ZERO,
            y_max: swf::Twips::from_pixels(550.0),
        },
        frame_rate: swf::Fixed8::from_f32(24.0),
        num_frames: 1,
    };
    let tags = [
        swf::Tag::FileAttributes(swf::FileAttributes::IS_ACTION_SCRIPT_3),
        swf::Tag::ShowFrame,
    ];
    let mut bytes = Vec::new();
    swf::write_swf(&header, &tags, &mut bytes).expect("root movie");
    // (`AQW_ROOT_URL`: another address for the root movie; see `aqw_early_scripts`.)
    let url = std::env::var("AQW_ROOT_URL").unwrap_or_else(|_| "file:///aqw_bench.swf".to_string());
    SwfMovieData::from_data(&bytes, url, None, None).expect("root")
}

#[test]
#[ignore]
fn aqw_load_bench() {
    let dir = std::env::var("AQW_CORPUS").expect("AQW_CORPUS: a folder of AQW .swf files");
    let repeat: usize = std::env::var("AQW_REPEAT")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(3);
    let mut files = Vec::new();
    swf_files(std::path::Path::new(&dir), &mut files);
    files.sort();
    let data: Vec<(String, Vec<u8>)> = files
        .iter()
        .filter_map(|path| Some((path.display().to_string(), std::fs::read(path).ok()?)))
        .collect();
    let file_bytes: usize = data.iter().map(|(_, bytes)| bytes.len()).sum();

    println!(
        "  display object base: {} bytes, bitmap cache: {} bytes",
        std::mem::size_of::<crate::display_object::DisplayObjectBase<'_>>(),
        std::mem::size_of::<crate::display_object::BitmapCache>(),
    );
    let start_heap = heap();
    let player = PlayerBuilder::new().with_movie(root_movie()).build();
    let mut player = player.lock().expect("player");
    player.set_is_playing(true);
    let frame = FloatDuration::from_millis(1000.0 / 24.0);
    for _ in 0..3 {
        player.tick(frame);
    }
    let base_heap = heap();
    // `AQW_SHARED_DOMAIN=1`: every file into one application domain that stays, as the game
    // loads the other players' items (its `World.loaderD`, new only at a login): their
    // classes stay, and so do their libraries.
    let shared_domain = std::env::var_os("AQW_SHARED_DOMAIN").is_some();
    let census = std::env::var_os("AQW_CENSUS").is_some();
    if census {
        census::start();
    }

    let started = Instant::now();
    let (mut loaded, mut failed) = (0usize, 0usize);
    for round in 0..repeat {
        for (name, bytes) in &data {
            let ok = player.mutate_with_update_context(|context| {
                // As the game client's code (its domain), which is what calls `Loader` in AQW.
                let domain = context.avm2.stage_domain();
                let mut activation = Activation::from_domain(context, domain);
                let load = |activation: &mut Activation<'_, '_>| -> Result<(), String> {
                    let loader_class = activation.avm2().classes().loader;
                    let loader = loader_class
                        .construct(activation, &[])
                        .map_err(|e| format!("{e:?}"))?;
                    let storage = ByteArrayStorage::from_vec(activation.context, bytes.clone());
                    let byte_array = ByteArrayObject::from_storage(activation.context, storage);
                    let load_bytes = AvmString::new_utf8(activation.gc(), "loadBytes");
                    let mut args = vec![Value::from(byte_array)];
                    if shared_domain {
                        // `new LoaderContext(false, <one domain for every load>)`
                        let domain = activation.context.avm2.stage_domain();
                        let domain: Value<'_> =
                            crate::avm2::object::DomainObject::from_domain(activation, domain)
                                .into();
                        let get = AvmString::new_utf8(activation.gc(), "getDefinition");
                        let name =
                            AvmString::new_utf8(activation.gc(), "flash.system.LoaderContext");
                        let context = domain
                            .call_public_property(
                                get,
                                FunctionArgs::from_slice(&[name.into()]),
                                activation,
                            )
                            .and_then(|class| {
                                let args = [false.into(), domain];
                                class.construct(activation, FunctionArgs::from_slice(&args))
                            })
                            .map_err(|e| format!("{e:?}"))?;
                        args.push(context);
                    }
                    loader
                        .call_public_property(
                            load_bytes,
                            FunctionArgs::from_slice(&args),
                            activation,
                        )
                        .map_err(|e| format!("{e:?}"))?;
                    let stage = activation.context.stage.object2().ok_or("no AS3 stage")?;
                    let add_child = AvmString::new_utf8(activation.gc(), "addChild");
                    Value::from(stage)
                        .call_public_property(
                            add_child,
                            FunctionArgs::from_slice(&[loader]),
                            activation,
                        )
                        .map_err(|e| format!("{e:?}"))?;
                    Ok(())
                };
                match load(&mut activation) {
                    Ok(()) => true,
                    Err(e) => {
                        if round == 0 {
                            eprintln!("load failed: {name}: {e}");
                        }
                        false
                    }
                }
            });
            if ok {
                loaded += 1;
            } else {
                failed += 1;
            }
            // A few frames for each, as the game runs while gear streams in: preloading,
            // the class definitions, the first frames.
            for _ in 0..2 {
                player.tick(frame);
            }
        }
    }
    // Settle: the last loads finish, and the garbage collector catches up.
    for _ in 0..48 {
        player.tick(frame);
    }
    let elapsed = started.elapsed();
    let end_heap = heap();
    let (parsed, shared) = crate::display_object::graphic::shared_shapes::counts();
    let movies = player.mutate_with_update_context(|context| context.library.loaded_movie_count());

    println!(
        "AQW load benchmark: {} files ({:.1} MB), {repeat} rounds",
        data.len(),
        file_bytes as f64 / MB
    );
    println!(
        "  loads: {loaded} ok, {failed} failed, {:.1} s ({:.2} ms per load)",
        elapsed.as_secs_f64(),
        elapsed.as_secs_f64() * 1000.0 / loaded.max(1) as f64
    );
    println!(
        "  player alone: {:.1} MB",
        (base_heap - start_heap) as f64 / MB
    );
    println!(
        "  heap from the loads: {:.1} MB ({:.2} MB per load), {movies} movies alive",
        (end_heap - base_heap) as f64 / MB,
        (end_heap - base_heap) as f64 / MB / loaded.max(1) as f64
    );
    println!("  shape tags: parsed {parsed}, shared {shared}");
    // `AQW_CENSUS=after`: of what is left once everything is off the stage (`AQW_UNLOAD`).
    let census_after = std::env::var("AQW_CENSUS").is_ok_and(|when| when == "after");
    if census && !census_after {
        census::report(loaded);
    }

    // A burst of repeated stage walks, like the gotos during a fight. Run after
    // taking the normal load measurements so they remain directly comparable.
    if let Ok(value) = std::env::var("AQW_NESTED_FRAMES") {
        let repeats = value.parse::<usize>().expect("AQW_NESTED_FRAMES: a number");
        assert!(
            repeats > 0 && loaded > 0 && failed == 0,
            "need a nonempty, successful load"
        );
        player.mutate_with_update_context(|context| {
            crate::display_object::settle::bench_nested(context, repeats);
        });
    }

    // `AQW_STAY_FRAMES=<n>`: everything stays on the stage for n more frames: what testing
    // libraries that are all in use costs (their revival at the end of each GC cycle).
    if let Some(frames) = std::env::var("AQW_STAY_FRAMES")
        .ok()
        .and_then(|n| n.parse::<usize>().ok())
    {
        let (tested0, revived0) = crate::library::library_gc_counts();
        let (_, sum0, count0) = crate::player::gc_finalize_micros(true);
        let stay_started = std::time::Instant::now();
        let mut longest_tick = 0.0f64;
        for _ in 0..frames {
            let tick = std::time::Instant::now();
            player.tick(frame);
            longest_tick = longest_tick.max(tick.elapsed().as_secs_f64() * 1000.0);
        }
        let (tested, revived) = crate::library::library_gc_counts();
        let (longest, sum, count) = crate::player::gc_finalize_micros(true);
        let (alive, freed) = player.mutate_with_update_context(|context| {
            (
                context.library.loaded_movie_count(),
                context.library.freed_movie_count(),
            )
        });
        println!(
            "  all on stage, {frames} frames ({:.1} s): {} GC cycles, {} libraries tested, {} revived, {freed} freed, {alive} alive; steps at a cycle's end: longest {:.2} ms, {:.2} ms a cycle; longest frame {:.1} ms",
            stay_started.elapsed().as_secs_f64(),
            count - count0,
            tested - tested0,
            revived - revived0,
            longest as f64 / 1000.0,
            (sum - sum0) as f64 / 1000.0 / (count - count0).max(1) as f64,
            longest_tick
        );
    }

    // `AQW_UNLOAD=1`: takes every loader off the stage again and lets the collector run
    // (`AQW_UNLOAD_FRAMES` frames, default 2000; set `RUFFLE_GC_CYCLE_SECONDS=0.25` so it
    // gets through enough cycles): how many of the movies' libraries are freed (see
    // `Library::finalize_movie_libraries`), and what is left of the heap.
    if std::env::var_os("AQW_UNLOAD").is_some() {
        player.mutate_with_update_context(|context| {
            let domain = context.avm2.stage_domain();
            let mut activation = Activation::from_domain(context, domain);
            if let Some(stage) = activation.context.stage.object2() {
                let remove_children = AvmString::new_utf8(activation.gc(), "removeChildren");
                if let Err(e) = Value::from(stage).call_public_property(
                    remove_children,
                    FunctionArgs::from_slice(&[]),
                    &mut activation,
                ) {
                    eprintln!("removeChildren failed: {e:?}");
                }
            }
        });
        // `AQW_COLLECT_NOW=1`: what "Free memory now" does (`free_unused_libraries_now`),
        // two frames after the loaders went.
        if std::env::var_os("AQW_COLLECT_NOW").is_some() {
            for _ in 0..2 {
                player.tick(frame);
            }
            let heap_before = heap();
            let (freed, ms) = player.free_unused_libraries_now();
            let alive =
                player.mutate_with_update_context(|context| context.library.loaded_movie_count());
            println!(
                "  free now: {freed} libraries freed in {ms:.0} ms, {alive} movies alive, heap {:.1} -> {:.1} MB",
                (heap_before - base_heap) as f64 / MB,
                (heap() - base_heap) as f64 / MB
            );
        }
        let frames: usize = std::env::var("AQW_UNLOAD_FRAMES")
            .ok()
            .and_then(|n| n.parse().ok())
            .unwrap_or(2000);
        let (_, _, count0) = crate::player::gc_finalize_micros(true);
        let mut curve = Vec::new();
        for i in 0..frames {
            player.tick(frame);
            if (i + 1) % (frames / 16).max(1) == 0 {
                let alive = player
                    .mutate_with_update_context(|context| context.library.loaded_movie_count());
                let (_, _, count) = crate::player::gc_finalize_micros(false);
                curve.push(format!("{} cycles: {alive}", count - count0));
            }
        }
        let (alive, freed) = player.mutate_with_update_context(|context| {
            (
                context.library.loaded_movie_count(),
                context.library.freed_movie_count(),
            )
        });
        if census_after {
            census::report(loaded);
        }
        // `AQW_DROP_LIBS=1`: what the libraries nobody shows still hold, at the most.
        if std::env::var_os("AQW_DROP_LIBS").is_some() {
            let before = heap();
            let dropped = player
                .mutate_with_update_context(|context| context.library.bench_drop_characters());
            for _ in 0..600 {
                player.tick(frame);
            }
            println!(
                "  {dropped} characters dropped: heap from the loads {:.1} -> {:.1} MB",
                (before - base_heap) as f64 / MB,
                (heap() - base_heap) as f64 / MB
            );
        }
        let (longest, _, _) = crate::player::gc_finalize_micros(false);
        println!(
            "  off the stage again, {frames} frames later: {alive} movies alive, {freed} libraries freed, heap from the loads {:.1} MB; alive after {}; longest step at a cycle's end {:.2} ms",
            (heap() - base_heap) as f64 / MB,
            curve.join(", "),
            longest as f64 / 1000.0
        );
    }
}
/// What a click on a shop's row costs, with the game client's own rows:
/// `AQW_GAME=<Game….swf>`, `AQW_ROWS` rows on the stage (default 14, about what the list
/// shows), `AQW_CLICKS` times over (default 40). A click makes the list bind every row it
/// shows again (`LPFFrameShopAQ.refreshActiveRows`: `row.bind(item, root, selected,
/// equipped)`), and a row fits its name into its width by setting shorter and shorter texts
/// and measuring each. Only the rows' code runs: the client itself is never put on the stage,
/// there is no server and no account. Prints the time of a click, and a checksum of what the
/// rows show and where (the same before and after a change that is only about speed).
#[test]
#[ignore]
fn aqw_shop_rows() {
    let bytes = std::fs::read(std::env::var("AQW_GAME").expect("AQW_GAME: the client's .swf"))
        .expect("the file");
    let number = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .and_then(|n| n.parse().ok())
            .unwrap_or(default)
    };
    let (rows, clicks) = (number("AQW_ROWS", 14), number("AQW_CLICKS", 40));
    let player = PlayerBuilder::new().with_movie(root_movie()).build();
    let mut player = player.lock().expect("player");
    player.set_is_playing(true);
    let frame = FloatDuration::from_millis(1000.0 / 24.0);
    for _ in 0..3 {
        player.tick(frame);
    }

    load_client(&mut player, bytes);

    // The rows, with items of the kind a shop lists.
    let made = player.update(|context| -> Result<(), String> {
        let domain = context.avm2.stage_domain();
        let mut activation = Activation::from_domain(context, domain);
        let activation = &mut activation;
        let own: Value<'_> = crate::avm2::object::DomainObject::from_domain(activation, domain).into();
        macro_rules! class {
            ($name:expr) => {{
                let class_name = name(activation, $name);
                call(activation, own, "getDefinition", &[class_name.into()])?
            }};
        }
        macro_rules! object {
            ($($key:ident : $value:expr),* $(,)?) => {{
                let class = class!("Object");
                let object = class
                    .construct(activation, FunctionArgs::from_slice(&[]))
                    .map_err(|e| format!("{e:?}"))?;
                $(let value: Value<'_> = $value; set(activation, object, stringify!($key), value)?;)*
                object
            }};
        }
        let lookup = class!("flash.utils.getDefinitionByName");
        let level = object!(intLevel: 100.into());
        let avatar = object!(objData: level, dataLeaf: level);
        let description = name(activation, "Adventurer");
        let colour = class!("flash.geom.ColorTransform")
            .construct(activation, FunctionArgs::from_slice(&[]))
            .map_err(|e| format!("{e:?}"))?;
        let pattern = object!(COLOR: colour, sDesc: description.into());
        let patterns = object!();
        set(activation, patterns, "1", pattern)?;
        let world = object!(getClass: lookup, myAvatar: avatar, enhPatternTree: patterns);
        let clip = class!("flash.display.MovieClip");
        let root = clip
            .construct(activation, FunctionArgs::from_slice(&[]))
            .map_err(|e| format!("{e:?}"))?;
        set(activation, root, "world", world)?;
        let holder = clip
            .construct(activation, FunctionArgs::from_slice(&[]))
            .map_err(|e| format!("{e:?}"))?;
        let stage = stage(activation);
        call(activation, stage, "addChild", &[holder])?;
        set(activation, holder, "root_", root)?;
        let list = class!("Array")
            .construct(activation, FunctionArgs::from_slice(&[]))
            .map_err(|e| format!("{e:?}"))?;
        set(activation, holder, "items", list)?;
        let row_class = class!("LPFElementInvAQRow");
        const NAMES: [&str; 7] = [
            "Frozen Dark Knight Armet of the Northern Wastes",
            "Blade of Awe",
            "Winter Guardian's Enchanted Longcoat and Scarf",
            "Dual Icebound Reavers",
            "Frostval Spirit Companion of Eternal Merriment",
            "Hood",
            "Cape of the Shattered Glacier (Animated, Rare)",
        ];
        for i in 0..rows {
            let row = row_class
                .construct(activation, FunctionArgs::from_slice(&[]))
                .map_err(|e| format!("a row: {e:?}"))?;
            call(activation, holder, "addChild", &[row])?;
            set(activation, row, "y", ((i * 30) as i32).into())?;
            let item_name = name(activation, NAMES[i % NAMES.len()]);
            let kind = name(activation, "Helm");
            let slot = name(activation, "he");
            let icon = name(activation, "flash.display.Sprite");
            let item = object!(
                ItemID: (1000 + i as i32).into(),
                sName: item_name.into(),
                sType: kind.into(),
                sES: slot.into(),
                sIcon: icon.into(),
                sFile: Value::Null,
                iLvl: (10 + i as i32).into(),
                iQty: 1.into(),
                iStk: 1.into(),
                bUpg: ((i % 3 == 0) as i32).into(),
                bCoins: ((i % 4 == 0) as i32).into(),
                iCost: (1500 * (i as i32 + 1)).into(),
                iRty: 10.into(),
                EnhID: 0.into(),
                PatternID: 1.into(),
                EnhPatternID: 1.into(),
                EnhLvl: 0.into(),
            );
            call(activation, list, "push", &[item])?;
        }
        Ok(())
    });
    made.expect("the rows");
    for _ in 0..3 {
        player.tick(frame);
    }
    player.render();

    let mut times = Vec::new();
    let mut checksum = 0u64;
    for click in 0..clicks {
        let started = Instant::now();
        let bound = player.update(|context| -> Result<u64, String> {
            let domain = context.avm2.stage_domain();
            let mut activation = Activation::from_domain(context, domain);
            let activation = &mut activation;
            let stage = stage(activation);
            let holder = call(activation, stage, "getChildAt", &[1.into()])?;
            let root = get(activation, holder, "root_")?;
            let list = get(activation, holder, "items")?;
            for i in 0..rows {
                let row = call(activation, holder, "getChildAt", &[(i as i32).into()])?;
                let item = get(activation, list, &i.to_string())?;
                let cost = name(activation, "1,500");
                set(
                    activation,
                    row,
                    "priceText",
                    if i % 2 == 0 { cost.into() } else { Value::Null },
                )?;
                call(
                    activation,
                    row,
                    "bind",
                    &[item, root, (i == click % rows).into(), false.into()],
                )?;
            }
            Ok(0)
        });
        bound.expect("bind");
        times.push(started.elapsed().as_secs_f64() * 1000.0);
        player.tick(frame);
        player.render();
        checksum = checksum.rotate_left(7)
            ^ player.mutate_with_update_context(|context| shown(context.stage.into()));
    }
    let first = times[0];
    times.sort_by(f64::total_cmp);
    println!(
        "a click with {rows} rows: median {:.2} ms, longest {:.2} ms, the first {first:.2} ms; what is shown: {checksum:016x}",
        times[times.len() / 2],
        times[times.len() - 1]
    );
}

/// As `aqw_shop_rows`, with the client's whole shop window (`LPFLayoutInvShopEnh`: the list,
/// the preview with the item's description, the buttons) and clicks on its rows, one after
/// another. `AQW_ITEMS` items in the shop (default 60), `AQW_OWNED` in the character's
/// inventory (default 0: the window's hidden second list shows those). Device fonts are Windows' own.
/// Nothing is loaded for the preview: there is no server.
#[test]
#[ignore]
fn aqw_shop_clicks() {
    let bytes = std::fs::read(std::env::var("AQW_GAME").expect("AQW_GAME: the client's .swf"))
        .expect("the file");
    let number = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .and_then(|n| n.parse().ok())
            .unwrap_or(default)
    };
    let (items, clicks, owned) = (
        number("AQW_ITEMS", 60),
        number("AQW_CLICKS", 40),
        number("AQW_OWNED", 0),
    );
    let player = PlayerBuilder::new().with_movie(root_movie()).build();
    let mut player = player.lock().expect("player");
    for (font, name) in [
        (crate::font::DefaultFont::Sans, "Arial"),
        (crate::font::DefaultFont::Serif, "Times New Roman"),
        (crate::font::DefaultFont::Typewriter, "Courier New"),
    ] {
        player.set_default_font(font, vec![name.to_string()]);
    }
    player.set_is_playing(true);
    let frame = FloatDuration::from_millis(1000.0 / 24.0);
    for _ in 0..3 {
        player.tick(frame);
    }
    // (`AQW_ASSETS`: the client's artwork file, with the icons.)
    let assets = std::env::var("AQW_ASSETS")
        .ok()
        .map(|assets| std::fs::read(assets).expect("the artwork file"));
    open_shop(&mut player, bytes, assets, items, owned);
    for _ in 0..12 {
        player.tick(frame);
    }
    player.render();

    // `AQW_WHEEL=<pixels>`: the list is moved up that far at once by a script (as its scroll bar
    // does), a few times over: what moves, and whether interpolation takes it for a list.
    if let Some(pixels) = std::env::var("AQW_WHEEL")
        .ok()
        .and_then(|n| n.parse::<f64>().ok())
    {
        shop_wheel(&mut player, pixels);
        return;
    }

    if let Some(seed) = std::env::var("AQW_STORY").ok().and_then(|n| n.parse().ok()) {
        shop_story(&mut player, clicks, seed);
        return;
    }

    cpu::watch();
    let mut times = Vec::new();
    let mut checksum = 0u64;
    let mut rows = 0;
    for click in 0..clicks {
        as3_time::start();
        cpu::on(true);
        let started = Instant::now();
        let clicked = player.update(|context| -> Result<usize, String> {
            let mut found = Vec::new();
            all_of_class(context.stage.into(), "LPFElementInvAQRow", &mut found);
            if found.is_empty() {
                return Err("no rows".to_string());
            }
            let domain = context.avm2.stage_domain();
            let mut activation = Activation::from_domain(context, domain);
            let activation = &mut activation;
            let own: Value<'_> =
                crate::avm2::object::DomainObject::from_domain(activation, domain).into();
            let class_name = name(activation, "flash.events.MouseEvent");
            let class = call(activation, own, "getDefinition", &[class_name.into()])?;
            let kind = name(activation, "click");
            let event = class
                .construct(activation, FunctionArgs::from_slice(&[kind.into()]))
                .map_err(|e| format!("{e:?}"))?;
            call(
                activation,
                found[click % found.len()],
                "dispatchEvent",
                &[event],
            )?;
            Ok(found.len())
        });
        cpu::on(false);
        as3_time::pause();
        rows = clicked.expect("a click");
        times.push(started.elapsed().as_secs_f64() * 1000.0);
        player.tick(frame);
        player.render();
        checksum = checksum.rotate_left(7)
            ^ player.mutate_with_update_context(|context| shown(context.stage.into()));
    }
    as3_time::report(clicks as f64);
    cpu::report();
    let first = times[0];
    times.sort_by(f64::total_cmp);
    println!(
        "a click in the shop window ({rows} rows, {items} items, {owned} owned): median {:.2} ms, longest {:.2} ms, the first {first:.2} ms; what is shown: {checksum:016x}",
        times[times.len() / 2],
        times[times.len() - 1]
    );
}

/// See `AQW_WHEEL`.
fn shop_wheel(player: &mut crate::player::Player, pixels: f64) {
    use crate::display_object::{DisplayObject, TDisplayObjectContainer, interp, is_scrolled_list};
    fn places<'gc>(of: DisplayObject<'gc>, out: &mut Vec<(DisplayObject<'gc>, f64)>) {
        out.push((of, of.y().to_pixels()));
        for child in of
            .as_container()
            .into_iter()
            .flat_map(|c| c.iter_render_list())
        {
            places(child, out);
        }
    }
    interp::set_enabled(true);
    player.tick(FloatDuration::from_millis(1000.0 / 24.0));
    player.render();
    let mut last = std::collections::HashMap::new();
    for frame in 0..12 {
        if frame % 4 == 0 {
            println!("frame {frame}: {pixels} px");
            let moved = player.update(|context| -> Result<(), String> {
                let mut rows = Vec::new();
                all_of_class(context.stage.into(), "LPFElementInvAQRow", &mut rows);
                let mut activation = Activation::from_nothing(context);
                let activation = &mut activation;
                let list = get(activation, *rows.first().ok_or("no rows")?, "parent")?;
                let object = list
                    .as_object()
                    .and_then(|list| list.as_display_object())
                    .ok_or("no list")?;
                if frame == 0 {
                    println!("  {} rows; next to the list:", rows.len());
                    for sibling in object
                        .parent()
                        .and_then(|p| p.as_container())
                        .into_iter()
                        .flat_map(|p| p.iter_render_list())
                    {
                        println!(
                            "  {:?} at {:.0}, {:.0} high, depth {}, clip depth {}, masked {}",
                            sibling
                                .name()
                                .map(|name| name.to_string())
                                .unwrap_or_default(),
                            sibling.y().to_pixels(),
                            sibling.height(),
                            sibling.depth(),
                            sibling.clip_depth(),
                            sibling.masker().is_some(),
                        );
                    }
                }
                let y = object.y().to_pixels() - pixels;
                set(activation, list, "y", y.into())
            });
            moved.expect("the list");
        }
        player.tick(FloatDuration::from_millis(1000.0 / 24.0));
        player.mutate_with_update_context(|context| {
            let mut all = Vec::new();
            places(context.stage.into(), &mut all);
            for (object, y) in all {
                let before = last.insert(object.as_ptr() as usize, y).unwrap_or(y);
                if (y - before).abs() > 0.5 {
                    println!(
                        "  {:?} moved {:.1} px (its height {:.0}); a list: {}",
                        object
                            .name()
                            .map(|name| name.to_string())
                            .unwrap_or_default(),
                        y - before,
                        object.height(),
                        is_scrolled_list(object, None),
                    );
                }
            }
        });
        player.render();
    }
    interp::set_enabled(false);
}

/// `AQW_STORY=<seed>`: a series of things done in the shop window (rows clicked, items bought,
/// the list of owned items shown, used and hidden again), and what can be seen after each, to
/// compare `hidden_lists` with `RUFFLE_EAGER_LISTS=1`.
fn shop_story(player: &mut crate::player::Player, steps: usize, seed: u64) {
    let mut state = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    let mut random = move |below: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 20) as usize % below
    };
    let mut total = 0u64;
    let mut open = 0;
    let mut waited = 0;
    for step in 0..steps {
        let (action, which) = if step + 1 == steps {
            (6, 0)
        } else {
            (random(14), random(1000))
        };
        let started = Instant::now();
        let done = player.update(|context| -> Result<String, String> {
            let (mut rows, mut layouts, mut entries) = (Vec::new(), Vec::new(), Vec::new());
            all_of_class(context.stage.into(), "LPFElementInvAQRow", &mut rows);
            all_of_class(context.stage.into(), "LPFLayoutInvShopEnh", &mut layouts);
            all_of_class(context.stage.into(), "LPFElementListItemItem", &mut entries);
            let layout = *layouts.first().ok_or("no layout")?;
            let domain = context.avm2.stage_domain();
            let mut activation = Activation::from_domain(context, domain);
            let activation = &mut activation;
            let own: Value<'_> =
                crate::avm2::object::DomainObject::from_domain(activation, domain).into();
            let object = name(activation, "Object");
            let object = call(activation, own, "getDefinition", &[object.into()])?;
            let panel = get(activation, layout, "splitPanel")?;
            let panel_shown = matches!(get(activation, panel, "visible")?, Value::Bool(true));
            let target = match action {
                0..=4 if !rows.is_empty() => Some(rows[which % rows.len()]),
                9..=11 if panel_shown && !entries.is_empty() => {
                    Some(entries[which % entries.len()])
                }
                _ => None,
            };
            if let Some(target) = target {
                let class_name = name(activation, "flash.events.MouseEvent");
                let class = call(activation, own, "getDefinition", &[class_name.into()])?;
                let kind = name(activation, "click");
                let event = class
                    .construct(activation, FunctionArgs::from_slice(&[kind.into()]))
                    .map_err(|e| format!("{e:?}"))?;
                call(activation, target, "dispatchEvent", &[event])?;
                return Ok(if action <= 4 { "row" } else { "entry" }.to_string());
            }
            let kind = match action {
                5 | 12 => {
                    // Something was bought: one item more.
                    let items = get(activation, layout, "itemsInv")?;
                    let first = call(activation, items, "shift", &[])?;
                    // (`AQW_HOLES=1`: an empty inventory gets an entry without an item, which
                    // the list can't draw: what an error of its own does.)
                    if !matches!(first, Value::Undefined) || std::env::var_os("AQW_HOLES").is_some()
                    {
                        call(activation, items, "push", &[first])?;
                    }
                    "refreshItems"
                }
                6 | 7 => "showItemListB",
                8 => "refreshInv",
                13 => "showItemListBNoBtns",
                _ => return Ok("nothing".to_string()),
            };
            let event = object
                .construct(activation, FunctionArgs::from_slice(&[]))
                .map_err(|e| format!("{e:?}"))?;
            let text = name(activation, kind);
            set(activation, event, "eventType", text.into())?;
            call(activation, layout, "update", &[event])?;
            Ok(kind.to_string())
        });
        let time = started.elapsed().as_secs_f64() * 1000.0;
        for _ in 0..2 {
            player.tick(FloatDuration::from_millis(1000.0 / 24.0));
        }
        player.render();
        let (seen, split, waits) = player.mutate_with_update_context(|context| {
            let mut panels = Vec::new();
            all_of_class(context.stage.into(), "LPFPanelListShopInvB", &mut panels);
            let split = panels.iter().any(|panel| {
                panel
                    .as_object()
                    .and_then(|panel| panel.as_display_object())
                    .is_some_and(|panel| crate::display_object::TDisplayObject::visible(panel))
            });
            (
                seen(context.stage.into()),
                split,
                context.avm2.hidden_lists_waiting(),
            )
        });
        open += split as usize;
        waited += (waits > 0) as usize;
        total = total.rotate_left(7) ^ seen;
        println!(
            "story {step:3} {:<40} {seen:016x} {}|{time:.1} ms, {waits} waiting",
            done.unwrap_or_else(|error| format!("failed: {error}")),
            if split { "panel " } else { "" },
        );
    }
    println!(
        "a click story: {total:016x}, the panel shown after {open} of {steps} steps|{waited} waited"
    );
}

/// `shown`, only of what is visible.
fn seen(object: crate::display_object::DisplayObject<'_>) -> u64 {
    use crate::display_object::{DisplayObject, TDisplayObject, TDisplayObjectContainer};
    use std::hash::Hasher;
    if !object.visible() {
        return 0;
    }
    let mut hash = fnv::FnvHasher::default();
    hash.write(format!("{:?}", object.local_to_global_matrix()).as_bytes());
    if let DisplayObject::EditText(_) = object {
        hash.write_u64(shown(object));
    }
    if let Some(container) = object.as_container() {
        for child in container.iter_render_list() {
            hash.write_u64(seen(child));
        }
    }
    hash.finish()
}

/// The texts of every text field from `object` down, their formats, sizes and places.
fn shown(object: crate::display_object::DisplayObject<'_>) -> u64 {
    use crate::display_object::{DisplayObject, TDisplayObjectContainer};
    use std::hash::Hasher;
    let mut hash = fnv::FnvHasher::default();
    if let DisplayObject::EditText(text) = object {
        hash.write(text.text().to_string().as_bytes());
        let matrix = object.local_to_global_matrix();
        hash.write(
            format!(
                "{:?} {:?} {:?}",
                matrix,
                object.world_bounds(crate::display_object::BoundsMode::Engine),
                object.visible()
            )
            .as_bytes(),
        );
        for at in 0..text.text_length() {
            hash.write(format!("{:?}", text.text_format(at, at + 1)).as_bytes());
        }
    }
    if let Some(container) = object.as_container() {
        for child in container.iter_render_list() {
            hash.write_u64(shown(child));
        }
    }
    hash.finish()
}

/// The offline proof for `frame_lifecycle::early_scripts`, with a real colour-custom item:
/// `AQW_CC_FILE=<its .swf> AQW_CC_CLASS=<one of its part classes>` (a part whose coloured
/// pieces colour themselves from their first frame scripts). The part is made and put on the
/// stage between two frames, as the game builds an avatar's parts when a load finishes or its
/// load throttle's timer fires; then a picture is drawn, then a frame runs. Prints how many
/// frame scripts had run at each point and how many clips the picture drew with their script
/// still waiting (those are the ones seen in the colours they were drawn in). Run it once as
/// it is and once with `RUFFLE_EARLY_SCRIPTS=1`. Early scripts are only for the players' gear
/// files, told by their address: what `loadBytes` loads has the address of the movie that
/// loaded it, so `AQW_ROOT_URL` gives the test's root movie an address (one under
/// `/gamefiles/classes/` for a part that is to count as gear; without it, it does not).
#[test]
#[ignore]
fn aqw_early_scripts() {
    use crate::frame_lifecycle::early_scripts;
    let file = std::env::var("AQW_CC_FILE").expect("AQW_CC_FILE: a colour-custom item's .swf");
    let class = std::env::var("AQW_CC_CLASS").expect("AQW_CC_CLASS: a part class in it");
    let bytes = std::fs::read(&file).expect("the file");

    let player = PlayerBuilder::new().with_movie(root_movie()).build();
    let mut player = player.lock().expect("player");
    player.set_is_playing(true);
    let frame = FloatDuration::from_millis(1000.0 / 24.0);
    for _ in 0..3 {
        player.tick(frame);
    }
    let loaded = player.update(|context| -> Result<(), String> {
        let domain = context.avm2.stage_domain();
        let mut activation = Activation::from_domain(context, domain);
        let loader_class = activation.avm2().classes().loader;
        let loader = loader_class
            .construct(&mut activation, &[])
            .map_err(|e| format!("{e:?}"))?;
        let storage = ByteArrayStorage::from_vec(activation.context, bytes.clone());
        let byte_array = ByteArrayObject::from_storage(activation.context, storage);
        let load_bytes = AvmString::new_utf8(activation.gc(), "loadBytes");
        loader
            .call_public_property(
                load_bytes,
                FunctionArgs::from_slice(&[byte_array.into()]),
                &mut activation,
            )
            .map_err(|e| format!("{e:?}"))?;
        let stage = activation.context.stage.object2().ok_or("no AS3 stage")?;
        let add_child = AvmString::new_utf8(activation.gc(), "addChild");
        Value::from(stage)
            .call_public_property(
                add_child,
                FunctionArgs::from_slice(&[loader]),
                &mut activation,
            )
            .map_err(|e| format!("{e:?}"))?;
        Ok(())
    });
    loaded.expect("the load");
    for _ in 0..12 {
        player.tick(frame);
    }

    let scripts_before = early_scripts::all_scripts();
    let (_, early_before, drawn_before) = early_scripts::counts();
    // Between two frames: `new Part()`, `stage.addChild(part)`.
    let made = player.update(|context| -> Result<(), String> {
        let domain = context.avm2.stage_domain();
        let mut activation = Activation::from_domain(context, domain);
        let stage = Value::from(activation.context.stage.object2().ok_or("no AS3 stage")?);
        fn name<'gc>(activation: &mut Activation<'_, 'gc>, text: &str) -> AvmString<'gc> {
            AvmString::new_utf8(activation.gc(), text)
        }
        let get_child_at = name(&mut activation, "getChildAt");
        let loader = stage
            .call_public_property(
                get_child_at,
                FunctionArgs::from_slice(&[1.into()]),
                &mut activation,
            )
            .map_err(|e| format!("{e:?}"))?;
        let mut value = loader;
        for property in ["contentLoaderInfo", "applicationDomain"] {
            let property = name(&mut activation, property);
            value = value
                .get_public_property(property, &mut activation)
                .map_err(|e| format!("{e:?}"))?;
        }
        let get_definition = name(&mut activation, "getDefinition");
        let class_name = name(&mut activation, &class);
        let part_class = value
            .call_public_property(
                get_definition,
                FunctionArgs::from_slice(&[class_name.into()]),
                &mut activation,
            )
            .map_err(|e| format!("{e:?}"))?;
        let part = part_class
            .construct(&mut activation, FunctionArgs::from_slice(&[]))
            .map_err(|e| format!("{e:?}"))?;
        let add_child = name(&mut activation, "addChild");
        stage
            .call_public_property(
                add_child,
                FunctionArgs::from_slice(&[part]),
                &mut activation,
            )
            .map_err(|e| format!("{e:?}"))?;
        Ok(())
    });
    made.expect("the part");
    let scripts_made = early_scripts::all_scripts();
    let (_, early_made, _) = early_scripts::counts();

    player.render();
    let (_, _, drawn_picture) = early_scripts::counts();

    player.tick(frame);
    let scripts_frame = early_scripts::all_scripts();
    player.render();
    let (_, _, drawn_after) = early_scripts::counts();
    for _ in 0..5 {
        player.tick(frame);
    }
    let scripts_later = early_scripts::all_scripts();

    println!(
        "early scripts {}: frame scripts run when the part was on the stage: {} ({} of them early); clips in the first picture with their script still waiting: {}; scripts run by the next frame: {}; waiting in the picture after it: {}; scripts run in five more frames: {}",
        if early_scripts::enabled() {
            "ON"
        } else {
            "OFF"
        },
        scripts_made - scripts_before,
        early_made - early_before,
        drawn_picture - drawn_before,
        scripts_frame - scripts_made,
        drawn_after - drawn_picture,
        scripts_later - scripts_frame
    );
}

/// With `AQW_PROFILE=1`: the time each AS3 function takes on its own and with all it calls.
/// (Timing every call makes the whole slower; read the shares.)
pub(crate) mod as3_time {
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;
    use std::time::{Duration, Instant};

    #[derive(Default)]
    struct Sum {
        name: String,
        calls: u64,
        own: Duration,
        whole: Duration,
        /// How many calls of it are running (a recursive call's time is in the outer one's).
        running: u32,
    }

    // Turu: single TLS slot to stay within Android Bionic's 128 pthread_key_t limit.
    #[derive(Default)]
    struct HotspotsTls {
        on: Cell<bool>,
        stack: RefCell<Vec<(usize, Instant, Duration)>>,
        sums: RefCell<HashMap<usize, Sum>>,
    }

    thread_local! {
        static HOTSPOTS: HotspotsTls = HotspotsTls::default();
    }

    pub fn start() {
        HOTSPOTS.with(|tls| tls.on.set(std::env::var_os("AQW_PROFILE").is_some()));
    }

    pub fn pause() {
        HOTSPOTS.with(|tls| tls.on.set(false));
    }

    pub struct Timed(bool);

    pub fn enter(function: usize, name: impl FnOnce() -> String) -> Timed {
        HOTSPOTS.with(|tls| {
            if !tls.on.get() {
                return Timed(false);
            }
            {
                let mut sums = tls.sums.borrow_mut();
                let sum = sums.entry(function).or_insert_with(|| Sum {
                    name: name(),
                    ..Default::default()
                });
                sum.calls += 1;
                sum.running += 1;
            }
            tls.stack
                .borrow_mut()
                .push((function, Instant::now(), Duration::ZERO));
            Timed(true)
        })
    }

    impl Drop for Timed {
        fn drop(&mut self) {
            if !self.0 {
                return;
            }
            HOTSPOTS.with(|tls| {
                let mut stack = tls.stack.borrow_mut();
                let (function, started, inner) = stack.pop().expect("entered");
                let whole = started.elapsed();
                if let Some(caller) = stack.last_mut() {
                    caller.2 += whole;
                }
                let mut sums = tls.sums.borrow_mut();
                let sum = sums.get_mut(&function).expect("entered");
                sum.running -= 1;
                sum.own += whole.saturating_sub(inner);
                if sum.running == 0 {
                    sum.whole += whole;
                }
            });
        }
    }

    pub fn report(clicks: f64) {
        HOTSPOTS.with(|tls| {
            let sums = tls.sums.borrow();
            for by_whole in [false, true] {
                let mut sums: Vec<_> = sums.values().collect();
                sums.sort_by_key(|sum| {
                    std::cmp::Reverse(if by_whole { sum.whole } else { sum.own })
                });
                println!(
                    "  as3 by {} time, a click:",
                    if by_whole { "whole" } else { "own" }
                );
                for sum in sums.iter().take(45) {
                    println!(
                        "    as3 own {:8.3} ms, whole {:8.3} ms, {:7.1} calls  {}",
                        sum.own.as_secs_f64() * 1000.0 / clicks,
                        sum.whole.as_secs_f64() * 1000.0 / clicks,
                        sum.calls as f64 / clicks,
                        sum.name,
                    );
                }
            }
        });
    }
}
