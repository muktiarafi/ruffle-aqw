//! AQW build: Mugetsu puts a new version in place itself, if the player says so, and goes back
//! to the version before (Windows).
//!
//! There is no second program that does it, and nothing happens without a click. What is
//! downloaded is the same zip file the release's page offers, only from Mugetsu's own releases
//! on GitHub, and it's only used if its size and SHA-256 are what GitHub says about it. Windows
//! lets a running program's file be renamed, so the version that is running is kept next to the
//! new one, as "Mugetsu 3.0.0 (previous).exe": the menu goes back to it, and should the new one
//! not start at all, a double-click on it does. The new version runs from the next start on.
//!
//! Elsewhere (and if anything is not as expected) the release's page is opened, as before.

use crate::mugetsu::{Notice, VERSION, parse_version};
use sha2::{Digest, Sha256};
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime};

const RELEASES_API: &str = "https://api.github.com/repos/mugetsu-aqw/mugetsu/releases/latest";
const DOWNLOADS: &str = "https://github.com/mugetsu-aqw/mugetsu/releases/download/";

/// More than a release's zip and program will ever be.
const MOST_ZIP: u64 = 100 << 20;
const MOST_FILE: u64 = 300 << 20;

pub type Version = (u32, u32, u32);

/// "3.0.1"
pub fn written((major, minor, patch): Version) -> String {
    format!("{major}.{minor}.{patch}")
}

type Failed = Box<dyn std::error::Error + Send + Sync>;

/// The newest release.
#[derive(Debug)]
pub struct Release {
    /// "3.0.1"
    pub version: String,
    /// What can be put in place from here.
    pub package: Option<Package>,
}

/// A release's file for this system.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Package {
    pub version: String,
    url: String,
    size: u64,
    /// Lower case.
    sha256: String,
}

#[cfg(test)]
impl Package {
    pub fn for_tests() -> Self {
        Self {
            version: String::new(),
            url: String::new(),
            size: 0,
            sha256: String::new(),
        }
    }
}

/// `RUFFLE_TEST_UPDATE_SERVER=<port>` (testing): a server on this PC in GitHub's place.
fn test_server() -> Option<String> {
    let port: u16 = std::env::var("RUFFLE_TEST_UPDATE_SERVER")
        .ok()?
        .trim()
        .parse()
        .ok()?;
    Some(format!("http://127.0.0.1:{port}/"))
}

fn client(most_time: Duration) -> reqwest::Result<reqwest::blocking::Client> {
    reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(most_time)
        .user_agent(format!("Mugetsu/{VERSION}"))
        .build()
}

pub fn latest_release() -> Result<Release, Failed> {
    let server = test_server();
    let api = server
        .as_ref()
        .map_or(RELEASES_API.to_string(), |server| format!("{server}latest"));
    let body = client(Duration::from_secs(15))?
        .get(api)
        .header("Accept", "application/vnd.github+json")
        .send()?
        .error_for_status()?
        .text()?;
    read_release(&body, server.as_deref().unwrap_or(DOWNLOADS))
}

/// What GitHub says about a release, whose files have to be below `downloads`.
fn read_release(body: &str, downloads: &str) -> Result<Release, Failed> {
    let release: serde_json::Value = serde_json::from_str(body)?;
    let tag = release["tag_name"]
        .as_str()
        .ok_or("no tag_name in the release")?;
    let version = tag.trim_start_matches('v').to_string();
    let name = format!("Mugetsu-{version}-windows.zip");
    let assets = release["assets"].as_array().map_or(&[][..], Vec::as_slice);
    let package = assets
        .iter()
        .find(|asset| asset["name"] == *name)
        .and_then(|asset| {
            let url = asset["browser_download_url"].as_str()?;
            let sha256 = asset["digest"]
                .as_str()?
                .strip_prefix("sha256:")?
                .to_ascii_lowercase();
            let whole = sha256.len() == 64 && sha256.bytes().all(|c| c.is_ascii_hexdigit());
            let size = asset["size"].as_u64()?;
            let ours = url
                .strip_prefix(downloads)
                .is_some_and(|rest| !rest.contains(".."));
            (whole && ours && (1..=MOST_ZIP).contains(&size)).then(|| Package {
                version: version.clone(),
                url: url.to_string(),
                size,
                sha256,
            })
        });
    // (The version becomes part of a file's name.)
    let package = package.filter(|_| cfg!(windows) && parse_version(&version).is_some());
    Ok(Release { version, package })
}

/// Where this Mugetsu is, and how the version before it is called.
struct Place {
    dir: PathBuf,
    /// "Mugetsu"
    name: String,
    /// This program is one that was kept (see `kept`): the player started that.
    is_kept: bool,
}

const KEPT: &str = " (previous)";

impl Place {
    fn here() -> Option<Self> {
        Self::of(&std::env::current_exe().ok()?)
    }

    fn of(exe: &Path) -> Option<Self> {
        let dir = exe.parent()?.to_path_buf();
        let stem = exe.file_stem()?.to_str()?;
        let kept = stem
            .strip_suffix(KEPT)
            .and_then(|stem| stem.rsplit_once(' '));
        let kept = kept.filter(|(_, version)| parse_version(version).is_some());
        let name = kept.map_or(stem, |(name, _)| name).to_string();
        Some(Self {
            dir,
            name,
            is_kept: kept.is_some(),
        })
    }

    fn program(&self) -> PathBuf {
        self.dir.join(format!("{}.exe", self.name))
    }

    fn kept_as(&self, version: &str) -> PathBuf {
        self.dir.join(format!("{} {version}{KEPT}.exe", self.name))
    }

    /// A file on its way: never started, and gone again at the end.
    fn passing(&self) -> PathBuf {
        self.dir.join(format!("{}.exe.new", self.name))
    }

    /// The versions kept here (one, normally), with their files.
    fn kept(&self) -> Vec<(Version, PathBuf)> {
        let files = std::fs::read_dir(&self.dir).into_iter().flatten().flatten();
        let kept = files.filter_map(|file| {
            let name = file.file_name();
            let version = name.to_str()?.strip_prefix(&self.name)?.strip_prefix(' ')?;
            let version = version.strip_suffix(".exe")?.strip_suffix(KEPT)?;
            Some((parse_version(version)?, file.path()))
        });
        kept.collect()
    }

    fn go_back(&self, version: Version) -> Result<(), Failed> {
        let kept = self.kept().into_iter().find(|(kept, _)| *kept == version);
        let (_, file) = kept.ok_or("the previous version isn't there any more")?;
        let passing = self.passing();
        std::fs::rename(&file, &passing)?;
        if let Err(error) = self.swap_in(&passing, VERSION) {
            let _ = std::fs::rename(&passing, &file);
            return Err(error.into());
        }
        Ok(())
    }

    /// `file` becomes the program, and the program that is there now is kept as `version`.
    /// Whatever goes wrong, a program is left in its place.
    fn swap_in(&self, file: &Path, version: &str) -> std::io::Result<()> {
        let (program, kept) = (self.program(), self.kept_as(version));
        let older = self.kept();
        std::fs::rename(&program, &kept)?;
        if let Err(error) = std::fs::rename(file, &program) {
            std::fs::rename(&kept, &program)?;
            return Err(error);
        }
        // Only the last one is kept. (One that's running can't be deleted; next time then.)
        for (_, path) in older {
            if path != kept {
                let _ = std::fs::remove_file(path);
            }
        }
        Ok(())
    }
}

/// What the program's file was at the start (its size and time): another Mugetsu window may
/// have changed it since.
fn stamp(program: &Path) -> Option<(u64, SystemTime)> {
    let data = std::fs::metadata(program).ok()?;
    Some((data.len(), data.modified().ok()?))
}

static AT_START: OnceLock<Option<(u64, SystemTime)>> = OnceLock::new();

/// Called once at the start of the program.
pub fn note_program() {
    if cfg!(windows) {
        let _ = AT_START.set(Place::here().and_then(|place| stamp(&place.program())));
    }
}

fn is_as_at_start(place: &Place) -> bool {
    AT_START
        .get()
        .is_some_and(|at_start| at_start.is_some() && *at_start == stamp(&place.program()))
}

/// The version that can be gone back to, for the menu. (None between an update and the restart
/// into it.)
pub fn previous() -> Option<Version> {
    let place = Place::here().filter(|place| cfg!(windows) && !place.is_kept)?;
    let version = place.kept().into_iter().map(|(version, _)| version).max()?;
    is_as_at_start(&place).then_some(version)
}

/// Goes back to the version `previous` said (the present one is kept in its stead, so that the
/// same way leads back here).
pub fn go_back(version: Version) -> Result<(), Failed> {
    let place = Place::here().ok_or("where is this program?")?;
    if !is_as_at_start(&place) {
        return Err("another Mugetsu window has changed the version already".into());
    }
    place.go_back(version)?;
    // It's asked about again when a version newer than this one is out.
    crate::mugetsu::skip_update(VERSION);
    tracing::info!("Went back from Mugetsu {VERSION} to {}", written(version));
    Ok(())
}

/// The version that was put in place in this run can't be started: this one is again. Returns
/// whether there was anything to undo.
pub fn undo() -> bool {
    let kept = || {
        let place = Place::here().filter(|place| !place.is_kept && !is_as_at_start(place))?;
        std::fs::rename(place.kept_as(VERSION), place.program()).ok()
    };
    cfg!(windows) && kept().is_some()
}

/// Downloads `package` and puts it in place, while the game goes on; `tell` hears how that
/// ended.
pub fn start(package: Package, tell: impl FnOnce(Notice) + Send + 'static) {
    static BUSY: AtomicBool = AtomicBool::new(false);
    if BUSY.swap(true, Ordering::Relaxed) {
        return;
    }
    let work = move || {
        let version = package.version.clone();
        tracing::info!("Updating to Mugetsu {version}: {} bytes", package.size);
        let done = download(&package).and_then(|zip| {
            let place = Place::here().ok_or("where is this program?")?;
            put_in_place(&place, &zip, is_as_at_start(&place))
        });
        BUSY.store(false, Ordering::Relaxed);
        tell(match done {
            Ok(()) => {
                tracing::info!("Mugetsu {version} is in place; it runs from the next start on");
                Notice::Updated { version }
            }
            Err(error) => {
                tracing::warn!("The update to Mugetsu {version} failed: {error}");
                Notice::UpdateFailed { version }
            }
        });
    };
    if std::thread::Builder::new()
        .name("update".to_string())
        .spawn(work)
        .is_err()
    {
        BUSY.store(false, Ordering::Relaxed);
    }
}

/// The zip, if it's exactly the one GitHub says it is.
fn download(package: &Package) -> Result<Vec<u8>, Failed> {
    let answer = client(Duration::from_secs(30 * 60))?
        .get(&package.url)
        .send()?
        .error_for_status()?;
    let mut zip = Vec::with_capacity(package.size as usize);
    answer.take(package.size + 1).read_to_end(&mut zip)?;
    check(&zip, package)?;
    Ok(zip)
}

fn check(zip: &[u8], package: &Package) -> Result<(), Failed> {
    if zip.len() as u64 != package.size {
        return Err(format!("{} bytes instead of {}", zip.len(), package.size).into());
    }
    let sha256: String = Sha256::digest(zip)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    if sha256 != package.sha256 {
        return Err(format!("its SHA-256 is {sha256}, not {}", package.sha256).into());
    }
    Ok(())
}

/// Unpacks the release `zip` and makes it the program at `place` (`unchanged`: that is still
/// the version that is running).
fn put_in_place(place: &Place, zip: &[u8], unchanged: bool) -> Result<(), Failed> {
    let mut files = zip::ZipArchive::new(Cursor::new(zip))?;
    let mut read = |name: &str| -> Result<Vec<u8>, Failed> {
        // (Windows' own zips may be written with its slashes.)
        let names = files.file_names().flatten().map(|file| file.into_owned());
        let found = names.collect::<Vec<_>>();
        let found = found.iter().find(|file| file.replace('\\', "/") == name);
        let name = found.ok_or("it isn't in the zip")?;
        let file = files.by_name(name)?;
        let mut data = Vec::new();
        file.take(MOST_FILE).read_to_end(&mut data)?;
        Ok(data)
    };
    let program = read("Mugetsu/Mugetsu.exe")?;
    if !program.starts_with(b"MZ") {
        return Err("what's in it isn't a program".into());
    }
    if std::fs::read(place.program()).is_ok_and(|now| now == program) {
        // (Another Mugetsu window did it.)
        return Ok(());
    }
    if !unchanged {
        return Err("another Mugetsu window has changed the version already".into());
    }
    let passing = place.passing();
    let put = || -> Result<(), Failed> {
        std::fs::write(&passing, &program)?;
        // (An antivirus program may have taken it away again.)
        if std::fs::read(&passing)? != program {
            return Err("the new program can't be read back".into());
        }
        if place.is_kept {
            // The version before is running: the one that is replaced isn't wanted any more.
            std::fs::rename(&passing, place.program())?;
        } else {
            place.swap_in(&passing, VERSION)?;
        }
        Ok(())
    };
    let done = put();
    if done.is_err() {
        let _ = std::fs::remove_file(&passing);
        return done;
    }
    // The texts that came with the program, if this is still the folder they came in (not one
    // with a README of somebody else's).
    let licenses = place.dir.join("LICENSES");
    if licenses.join("Mugetsu-LICENSE-GPL-3.0.txt").exists() {
        for text in ["README.txt", "THIRD-PARTY-NOTICES.txt"] {
            if let Ok(data) = read(&format!("Mugetsu/{text}")) {
                let _ = std::fs::write(place.dir.join(text), data);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("mugetsu-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn write(&self, name: &str, text: &str) {
            std::fs::write(self.0.join(name), text).unwrap();
        }

        fn files(&self) -> Vec<(String, String)> {
            let files = std::fs::read_dir(&self.0).unwrap().flatten();
            let mut files: Vec<_> = files
                .filter(|file| file.file_type().unwrap().is_file())
                .map(|file| {
                    let text = std::fs::read_to_string(file.path()).unwrap();
                    (file.file_name().into_string().unwrap(), text)
                })
                .collect();
            files.sort();
            files
        }

        fn place(&self, exe: &str) -> Place {
            Place::of(&self.0.join(exe)).unwrap()
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn zip(files: &[(&str, &str)]) -> Vec<u8> {
        let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
        for (name, text) in files {
            zip.start_file(*name, zip::write::SimpleFileOptions::default())
                .unwrap();
            zip.write_all(text.as_bytes()).unwrap();
        }
        zip.finish().unwrap().into_inner()
    }

    fn named(files: &[(&str, &str)]) -> Vec<(String, String)> {
        files
            .iter()
            .map(|(name, text)| (name.to_string(), text.to_string()))
            .collect()
    }

    #[test]
    #[cfg(windows)]
    fn a_release_is_only_taken_from_its_own_page_with_its_sum() {
        let read = |name: &str, url: &str, digest: &str| {
            let body = serde_json::json!({ "tag_name": "v3.0.1", "assets": [
                { "name": "Mugetsu-3.0.1-linux.tar.gz" },
                { "name": name, "size": 5, "digest": digest, "browser_download_url": url },
            ]});
            let release = read_release(&body.to_string(), DOWNLOADS).unwrap();
            assert_eq!(release.version, "3.0.1");
            release.package
        };
        let zip = "Mugetsu-3.0.1-windows.zip";
        let url = &format!("{DOWNLOADS}v3.0.1/{zip}");
        let sum = &format!("sha256:{}", "aB".repeat(32));
        let package = read(zip, url, sum).unwrap();
        assert_eq!(package.sha256, "ab".repeat(32));
        assert_eq!(read("Other.zip", url, sum), None);
        assert_eq!(
            read(
                zip,
                "https://example.com/v3.0.1/Mugetsu-3.0.1-windows.zip",
                sum
            ),
            None
        );
        assert_eq!(
            read(zip, &format!("{DOWNLOADS}../../../x/{zip}"), sum),
            None
        );
        assert_eq!(read(zip, url, ""), None);
        assert_eq!(read(zip, url, "sha256:ab"), None);
        // A release nobody has added files to yet.
        let release = read_release(r#"{ "tag_name": "v3.0.1" }"#, DOWNLOADS).unwrap();
        assert_eq!(release.package, None);
    }

    #[test]
    fn a_file_that_isnt_the_one_announced_is_refused() {
        let mut package = Package {
            version: "3.0.1".into(),
            url: String::new(),
            size: 3,
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad".into(),
        };
        assert!(check(b"abc", &package).is_ok());
        assert!(check(b"abd", &package).is_err());
        assert!(check(b"ab", &package).is_err());
        package.size = 4;
        assert!(check(b"abc", &package).is_err());
    }

    #[test]
    fn a_new_version_takes_the_place_of_the_old_one_which_is_kept() {
        let folder = Folder::new("update");
        let kept = format!("Mugetsu {VERSION} (previous).exe");
        folder.write("Mugetsu.exe", "MZ now");
        folder.write("Mugetsu 2.9.9 (previous).exe", "MZ older");
        folder.write("Mugetsu notes (previous).exe", "somebody else's");
        folder.write("README.txt", "somebody else's");
        let place = folder.place("Mugetsu.exe");
        let new = zip(&[
            ("Mugetsu/Mugetsu.exe", "MZ new"),
            ("Mugetsu/README.txt", "new"),
        ]);

        // Nothing is touched if something's wrong with it.
        let before = folder.files();
        assert!(put_in_place(&place, b"no zip", true).is_err());
        assert!(put_in_place(&place, &zip(&[("Mugetsu.exe", "MZ new")]), true).is_err());
        assert!(put_in_place(&place, &zip(&[("Mugetsu/Mugetsu.exe", "text")]), true).is_err());
        // Or if another window has changed the program since this one was started.
        assert!(put_in_place(&place, &new, false).is_err());
        assert_eq!(folder.files(), before);

        put_in_place(&place, &new, true).unwrap();
        let after = [
            (kept.as_str(), "MZ now"),
            ("Mugetsu notes (previous).exe", "somebody else's"),
            ("Mugetsu.exe", "MZ new"),
            ("README.txt", "somebody else's"),
        ];
        let mut after = named(&after);
        after.sort();
        assert_eq!(folder.files(), after);
        assert_eq!(
            place.kept(),
            [(parse_version(VERSION).unwrap(), folder.0.join(&kept))]
        );
        // Again (from another window): it's there already.
        put_in_place(&place, &new, false).unwrap();
        assert_eq!(folder.files(), after);

        // In the folder it was unpacked to, the texts are changed too.
        std::fs::create_dir(folder.0.join("LICENSES")).unwrap();
        folder.write("LICENSES/Mugetsu-LICENSE-GPL-3.0.txt", "");
        let newer = zip(&[
            ("Mugetsu/Mugetsu.exe", "MZ newer"),
            ("Mugetsu/README.txt", "new"),
        ]);
        put_in_place(&place, &newer, true).unwrap();
        assert!(
            folder
                .files()
                .contains(&("README.txt".into(), "new".into()))
        );
    }

    #[test]
    fn the_kept_version_can_replace_a_new_one_that_doesnt_start() {
        let folder = Folder::new("update-kept");
        folder.write("Mugetsu.exe", "MZ broken");
        folder.write("Mugetsu 3.0.0 (previous).exe", "MZ good");
        let place = folder.place("Mugetsu 3.0.0 (previous).exe");
        assert!(place.is_kept && place.program() == folder.0.join("Mugetsu.exe"));
        put_in_place(&place, &zip(&[("Mugetsu/Mugetsu.exe", "MZ fixed")]), true).unwrap();
        let files = [
            ("Mugetsu 3.0.0 (previous).exe", "MZ good"),
            ("Mugetsu.exe", "MZ fixed"),
        ];
        assert_eq!(folder.files(), named(&files));
        // Names that only look like it.
        assert!(!folder.place("Mugetsu (previous).exe").is_kept);
        assert!(!folder.place("My Mugetsu.exe").is_kept);
    }

    #[test]
    fn going_back_keeps_the_version_that_is_left() {
        let folder = Folder::new("update-back");
        folder.write("Mugetsu.exe", "MZ now");
        folder.write("Mugetsu 2.9.9 (previous).exe", "MZ older");
        let place = folder.place("Mugetsu.exe");
        assert!(place.go_back((2, 9, 8)).is_err());
        place.go_back((2, 9, 9)).unwrap();
        let kept = format!("Mugetsu {VERSION} (previous).exe");
        assert_eq!(
            folder.files(),
            named(&[(&kept, "MZ now"), ("Mugetsu.exe", "MZ older")])
        );
    }

    #[test]
    fn a_program_is_left_if_the_new_one_cant_be_put_there() {
        let folder = Folder::new("update-fails");
        folder.write("Mugetsu.exe", "MZ now");
        let place = folder.place("Mugetsu.exe");
        assert!(place.swap_in(&folder.0.join("not there"), "3.0.0").is_err());
        assert_eq!(folder.files(), named(&[("Mugetsu.exe", "MZ now")]));
    }
}
