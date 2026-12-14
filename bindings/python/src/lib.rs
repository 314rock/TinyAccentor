use std::path::PathBuf;

use pyo3::{
    exceptions::{PyFileNotFoundError, PyOSError, PyPermissionError, PyValueError},
    prelude::*,
};
use tinyaccent_core::{Accentuator as Core, Options, StressFormat};

/// Context-aware stress placement using a local tinyAccent model.
#[pyclass(module = "tinyaccent", frozen)]
struct Accentuator {
    engine: Core,
}

#[pymethods]
impl Accentuator {
    /// Load a model once from an explicit filesystem path.
    #[new]
    fn new(model_path: PathBuf) -> PyResult<Self> {
        let bytes = std::fs::read(&model_path).map_err(|error| {
            let msg = format!("{}: {error}", model_path.display());
            match error.kind() {
                std::io::ErrorKind::NotFound => PyFileNotFoundError::new_err(msg),
                std::io::ErrorKind::PermissionDenied => PyPermissionError::new_err(msg),
                _ => PyOSError::new_err(msg),
            }
        })?;
        let engine = Core::from_bytes(&bytes).map_err(PyValueError::new_err)?;
        Ok(Self { engine })
    }

    /// Return the original text with stress marks, using the same formats as the CLI.
    #[pyo3(signature = (text, *, format="acute", normalize_apostrophes=false))]
    fn accentuate(
        &self,
        py: Python<'_>,
        text: &str,
        format: &str,
        normalize_apostrophes: bool,
    ) -> PyResult<String> {
        let format = match format {
            "acute" => StressFormat::AcuteAfterVowel,
            "plus-after" => StressFormat::PlusAfterVowel,
            "plus-before" => StressFormat::PlusBeforeVowel,
            "ipa" => StressFormat::IpaBeforeVowel,
            _ => {
                return Err(PyValueError::new_err(
                    "format must be acute, plus-after, plus-before, or ipa",
                ))
            }
        };
        let options = Options {
            format,
            normalize_apostrophes,
            ..Options::default()
        };
        Ok(py.detach(|| self.engine.accentuate(text, &options)))
    }
}

#[pymodule]
fn tinyaccent(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Accentuator>()?;
    Ok(())
}
