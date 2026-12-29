//! Zero-dependency CSV I/O, structured econometric [`Dataset`] container, and RFC 8259 JSON emitter.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::error::{QregError, QregResult};
use crate::linalg::Matrix;

/// Parsed raw CSV table with header column names and numeric row entries.
#[derive(Debug, Clone, PartialEq)]
pub struct CsvTable {
    /// Column headers in file order.
    pub headers: Vec<String>,
    /// Row-major numeric records (`rows[i]` has length `headers.len()`).
    pub rows: Vec<Vec<f64>>,
}

impl CsvTable {
    /// Returns the column index matching `name`, if present.
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h == name)
    }

    /// Extracts column `name` as an owned `Vec<f64>`.
    pub fn column(&self, name: &str) -> QregResult<Vec<f64>> {
        let col = self.column_index(name).ok_or(QregError::InvalidParameter {
            name: "column",
            reason: format!("CSV column '{name}' not found"),
        })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for row in &self.rows {
            if let Some(&v) = row.get(col) {
                out.push(v);
            }
        }
        Ok(out)
    }
}

/// Typed cell value supporting integer, floating-point, and string CSV columns.
#[derive(Debug, Clone, PartialEq)]
pub enum CsvCell {
    /// Exact 64-bit signed integer cell.
    Int(i64),
    /// IEEE-754 double-precision numeric cell.
    Float(f64),
    /// Arbitrary UTF-8 string cell.
    Text(String),
}

impl CsvCell {
    /// Attempts to view this cell as an `f64` (converting `Int` losslessly when in range).
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(i) => Some(*i as f64),
            Self::Float(v) if v.is_finite() => Some(*v),
            _ => None,
        }
    }

    /// Attempts to view this cell as an `i64`.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(i) => Some(*i),
            _ => None,
        }
    }
}

/// Typed CSV table supporting mixed `f64`, `i64`, and `String` columns.
#[derive(Debug, Clone, PartialEq)]
pub struct TypedCsvTable {
    /// Column headers in file order.
    pub headers: Vec<String>,
    /// Row-major typed records (`rows[i]` has length `headers.len()`).
    pub rows: Vec<Vec<CsvCell>>,
}

impl TypedCsvTable {
    /// Returns the column index matching `name`, if present.
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h == name)
    }

    /// Extracts column `name` as finite `f64` values (promoting `i64` cells automatically).
    pub fn column_f64(&self, name: &str) -> QregResult<Vec<f64>> {
        let col = self.column_index(name).ok_or(QregError::InvalidParameter {
            name: "column",
            reason: format!("CSV column '{name}' not found"),
        })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (r_idx, row) in self.rows.iter().enumerate() {
            let cell = row.get(col).ok_or(QregError::DimensionMismatch {
                context: "TypedCsvTable::column_f64",
                expected: self.headers.len(),
                got: row.len(),
            })?;
            let val = cell.as_f64().ok_or_else(|| QregError::CsvParseError {
                line: r_idx + 2,
                message: format!("column '{name}' contains non-numeric value {cell:?}"),
            })?;
            out.push(val);
        }
        Ok(out)
    }

    /// Extracts column `name` as `i64` values.
    pub fn column_i64(&self, name: &str) -> QregResult<Vec<i64>> {
        let col = self.column_index(name).ok_or(QregError::InvalidParameter {
            name: "column",
            reason: format!("CSV column '{name}' not found"),
        })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for (r_idx, row) in self.rows.iter().enumerate() {
            let cell = row.get(col).ok_or(QregError::DimensionMismatch {
                context: "TypedCsvTable::column_i64",
                expected: self.headers.len(),
                got: row.len(),
            })?;
            let val = cell.as_i64().ok_or_else(|| QregError::CsvParseError {
                line: r_idx + 2,
                message: format!("column '{name}' contains non-integer value {cell:?}"),
            })?;
            out.push(val);
        }
        Ok(out)
    }

    /// Extracts column `name` as UTF-8 strings (formatting integer or float cells if mixed).
    pub fn column_string(&self, name: &str) -> QregResult<Vec<String>> {
        let col = self.column_index(name).ok_or(QregError::InvalidParameter {
            name: "column",
            reason: format!("CSV column '{name}' not found"),
        })?;
        let mut out = Vec::with_capacity(self.rows.len());
        for row in &self.rows {
            let cell = row.get(col).ok_or(QregError::DimensionMismatch {
                context: "TypedCsvTable::column_string",
                expected: self.headers.len(),
                got: row.len(),
            })?;
            let s = match cell {
                CsvCell::Int(i) => i.to_string(),
                CsvCell::Float(f) => f.to_string(),
                CsvCell::Text(t) => t.clone(),
            };
            out.push(s);
        }
        Ok(out)
    }
}

/// Complete regression / counterfactual dataset container.
#[derive(Debug, Clone, PartialEq)]
pub struct Dataset {
    /// Response variable name (e.g. `"log_wage"`).
    pub y_name: String,
    /// Response vector `y` of length `n`.
    pub y: Vec<f64>,
    /// Regressor column names of length `p`.
    pub x_names: Vec<String>,
    /// Design matrix `X` (`n x p`).
    pub x: Matrix,
    /// Optional strictly positive observation weights of length `n`.
    pub weights: Option<Vec<f64>>,
    /// Optional integer cluster identifiers of length `n` (for cluster-robust SE / bootstrap).
    pub clusters: Option<Vec<usize>>,
    /// Optional binary group indicator `0` or `1` of length `n` (for CFM 2013 decomposition).
    pub group: Option<Vec<u8>>,
}

impl Dataset {
    /// Validates internal dimension consistency and finiteness of all arrays in the dataset.
    pub fn validate(&self) -> QregResult<()> {
        let n = self.y.len();
        let p = self.x.ncols();
        if p == 0 || n <= p {
            return Err(QregError::InsufficientObservations { n, p });
        }
        if self.x.nrows() != n {
            return Err(QregError::DimensionMismatch {
                context: "Dataset::validate (X rows vs y)",
                expected: n,
                got: self.x.nrows(),
            });
        }
        if self.x_names.len() != p {
            return Err(QregError::DimensionMismatch {
                context: "Dataset::validate (x_names vs X cols)",
                expected: p,
                got: self.x_names.len(),
            });
        }
        for (idx, &v) in self.y.iter().enumerate() {
            if !v.is_finite() {
                return Err(QregError::NonFiniteInput {
                    context: "Dataset::y",
                    index: idx,
                });
            }
        }
        if let Some(ref w) = self.weights {
            if w.len() != n {
                return Err(QregError::DimensionMismatch {
                    context: "Dataset::weights",
                    expected: n,
                    got: w.len(),
                });
            }
            for (idx, &val) in w.iter().enumerate() {
                if !val.is_finite() || val <= 0.0 {
                    return Err(QregError::InvalidWeight {
                        index: idx,
                        value: val,
                    });
                }
            }
        }
        if let Some(ref cl) = self.clusters {
            if cl.len() != n {
                return Err(QregError::DimensionMismatch {
                    context: "Dataset::clusters",
                    expected: n,
                    got: cl.len(),
                });
            }
        }
        if let Some(ref grp) = self.group {
            if grp.len() != n {
                return Err(QregError::DimensionMismatch {
                    context: "Dataset::group",
                    expected: n,
                    got: grp.len(),
                });
            }
            for (idx, &g) in grp.iter().enumerate() {
                if g > 1 {
                    return Err(QregError::InvalidParameter {
                        name: "group",
                        reason: format!("group indicator at row {idx} is {g}, expected 0 or 1"),
                    });
                }
            }
        }
        Ok(())
    }

    /// Returns the number of observations `n`.
    #[inline]
    pub fn n_obs(&self) -> usize {
        self.y.len()
    }

    /// Returns the number of regressors `p`.
    #[inline]
    pub fn n_params(&self) -> usize {
        self.x.ncols()
    }

    /// Converts this dataset into a [`CsvTable`] suitable for [`write_csv`].
    pub fn to_csv_table(&self) -> QregResult<CsvTable> {
        self.validate()?;
        let n = self.n_obs();
        let p = self.n_params();
        let mut headers = Vec::with_capacity(1 + p + 3);
        headers.push(self.y_name.clone());
        headers.extend(self.x_names.iter().cloned());
        if self.weights.is_some() {
            headers.push("weight".to_string());
        }
        if self.clusters.is_some() {
            headers.push("cluster".to_string());
        }
        if self.group.is_some() {
            headers.push("group".to_string());
        }

        let mut rows = Vec::with_capacity(n);
        for i in 0..n {
            let mut row = Vec::with_capacity(headers.len());
            row.push(self.y[i]);
            if let Some(x_row) = self.x.row(i) {
                row.extend_from_slice(x_row);
            }
            if let Some(ref w) = self.weights {
                row.push(w[i]);
            }
            if let Some(ref cl) = self.clusters {
                row.push(cl[i] as f64);
            }
            if let Some(ref grp) = self.group {
                row.push(f64::from(grp[i]));
            }
            rows.push(row);
        }
        Ok(CsvTable { headers, rows })
    }

    /// Builds a [`Dataset`] from a parsed [`CsvTable`] by naming response, regressor, and
    /// optional weight/cluster/group columns.
    pub fn from_csv_table(
        table: &CsvTable,
        y_col: &str,
        x_cols: &[String],
        weight_col: Option<&str>,
        cluster_col: Option<&str>,
        group_col: Option<&str>,
    ) -> QregResult<Self> {
        let n = table.rows.len();
        let p = x_cols.len();
        if p == 0 || n <= p {
            return Err(QregError::InsufficientObservations { n, p });
        }
        let y_idx = table
            .column_index(y_col)
            .ok_or(QregError::InvalidParameter {
                name: "y_col",
                reason: format!("response column '{y_col}' not found in CSV"),
            })?;
        let mut x_indices = Vec::with_capacity(p);
        for name in x_cols {
            let idx = table
                .column_index(name)
                .ok_or(QregError::InvalidParameter {
                    name: "x_cols",
                    reason: format!("regressor column '{name}' not found in CSV"),
                })?;
            x_indices.push(idx);
        }
        let w_idx =
            match weight_col {
                Some(name) => Some(table.column_index(name).ok_or(
                    QregError::InvalidParameter {
                        name: "weight_col",
                        reason: format!("weight column '{name}' not found in CSV"),
                    },
                )?),
                None => None,
            };
        let c_idx =
            match cluster_col {
                Some(name) => Some(table.column_index(name).ok_or(
                    QregError::InvalidParameter {
                        name: "cluster_col",
                        reason: format!("cluster column '{name}' not found in CSV"),
                    },
                )?),
                None => None,
            };
        let g_idx =
            match group_col {
                Some(name) => Some(table.column_index(name).ok_or(
                    QregError::InvalidParameter {
                        name: "group_col",
                        reason: format!("group column '{name}' not found in CSV"),
                    },
                )?),
                None => None,
            };

        let mut y = Vec::with_capacity(n);
        let mut x_data = Vec::with_capacity(n * p);
        let mut weights = w_idx.map(|_| Vec::with_capacity(n));
        let mut clusters = c_idx.map(|_| Vec::with_capacity(n));
        let mut group = g_idx.map(|_| Vec::with_capacity(n));

        for (r_idx, row) in table.rows.iter().enumerate() {
            y.push(row[y_idx]);
            for &xi in &x_indices {
                x_data.push(row[xi]);
            }
            if let (Some(idx), Some(ref mut w_vec)) = (w_idx, &mut weights) {
                w_vec.push(row[idx]);
            }
            if let (Some(idx), Some(ref mut c_vec)) = (c_idx, &mut clusters) {
                let raw = row[idx];
                if !raw.is_finite() || raw < 0.0 || (raw - raw.round()).abs() > 1e-9 {
                    return Err(QregError::CsvParseError {
                        line: r_idx + 2,
                        message: format!(
                            "invalid cluster id '{raw}': expected non-negative integer"
                        ),
                    });
                }
                c_vec.push(raw.round() as usize);
            }
            if let (Some(idx), Some(ref mut g_vec)) = (g_idx, &mut group) {
                let raw = row[idx];
                if (raw - 0.0).abs() <= 1e-9 {
                    g_vec.push(0);
                } else if (raw - 1.0).abs() <= 1e-9 {
                    g_vec.push(1);
                } else {
                    return Err(QregError::CsvParseError {
                        line: r_idx + 2,
                        message: format!("invalid group indicator '{raw}': expected 0 or 1"),
                    });
                }
            }
        }

        let ds = Self {
            y_name: y_col.to_string(),
            y,
            x_names: x_cols.to_vec(),
            x: Matrix::new(n, p, x_data)?,
            weights,
            clusters,
            group,
        };
        ds.validate()?;
        Ok(ds)
    }

    /// Builds a [`Dataset`] from a mixed-type [`TypedCsvTable`], supporting integer or string
    /// cluster identifiers (e.g. state abbreviations `"TN"`, `"CA"`) and binary group labels.
    pub fn from_typed_csv_table(
        table: &TypedCsvTable,
        y_col: &str,
        x_cols: &[String],
        weight_col: Option<&str>,
        cluster_col: Option<&str>,
        group_col: Option<&str>,
    ) -> QregResult<Self> {
        let n = table.rows.len();
        let p = x_cols.len();
        if p == 0 || n <= p {
            return Err(QregError::InsufficientObservations { n, p });
        }
        let y = table.column_f64(y_col)?;
        let mut x_cols_data = Vec::with_capacity(p);
        for name in x_cols {
            x_cols_data.push(table.column_f64(name)?);
        }
        let mut x_data = Vec::with_capacity(n * p);
        for i in 0..n {
            for col in &x_cols_data {
                x_data.push(col[i]);
            }
        }
        let weights = match weight_col {
            Some(name) => Some(table.column_f64(name)?),
            None => None,
        };
        let clusters = match cluster_col {
            Some(name) => {
                let raw_labels = table.column_string(name)?;
                let mut map: BTreeMap<String, usize> = BTreeMap::new();
                let mut ids = Vec::with_capacity(n);
                for lbl in raw_labels {
                    let next_id = map.len();
                    let id = *map.entry(lbl).or_insert(next_id);
                    ids.push(id);
                }
                Some(ids)
            }
            None => None,
        };
        let group = match group_col {
            Some(name) => {
                let col_idx = table
                    .column_index(name)
                    .ok_or(QregError::InvalidParameter {
                        name: "group_col",
                        reason: format!("group column '{name}' not found in CSV"),
                    })?;
                let mut grp = Vec::with_capacity(n);
                let mut text_levels: BTreeMap<String, u8> = BTreeMap::new();
                for (r_idx, row) in table.rows.iter().enumerate() {
                    match &row[col_idx] {
                        CsvCell::Int(0) => grp.push(0),
                        CsvCell::Int(1) => grp.push(1),
                        CsvCell::Float(v) if (*v - 0.0).abs() <= 1e-9 => grp.push(0),
                        CsvCell::Float(v) if (*v - 1.0).abs() <= 1e-9 => grp.push(1),
                        CsvCell::Text(s) => {
                            let next_g = text_levels.len();
                            if !text_levels.contains_key(s) && next_g >= 2 {
                                return Err(QregError::CsvParseError {
                                    line: r_idx + 2,
                                    message: format!(
                                        "group column '{name}' has more than 2 distinct labels"
                                    ),
                                });
                            }
                            let g = *text_levels.entry(s.clone()).or_insert(next_g as u8);
                            grp.push(g);
                        }
                        other => {
                            return Err(QregError::CsvParseError {
                                line: r_idx + 2,
                                message: format!(
                                    "invalid binary group indicator {other:?} in column '{name}'"
                                ),
                            })
                        }
                    }
                }
                Some(grp)
            }
            None => None,
        };

        let ds = Self {
            y_name: y_col.to_string(),
            y,
            x_names: x_cols.to_vec(),
            x: Matrix::new(n, p, x_data)?,
            weights,
            clusters,
            group,
        };
        ds.validate()?;
        Ok(ds)
    }
}

/// Parses a single RFC 4180 CSV line into unquoted string fields.
pub fn parse_csv_line(line: &str, line_num: usize) -> QregResult<Vec<String>> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut chars = line.chars().peekable();
    let mut in_quotes = false;
    let mut field_started = false;

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    current.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                current.push(ch);
            }
        } else {
            match ch {
                ',' => {
                    fields.push(current.trim().to_string());
                    current.clear();
                    field_started = false;
                }
                '"' if !field_started => {
                    in_quotes = true;
                    field_started = true;
                }
                c if c.is_whitespace() && !field_started => {}
                c => {
                    field_started = true;
                    current.push(c);
                }
            }
        }
    }
    if in_quotes {
        return Err(QregError::CsvParseError {
            line: line_num,
            message: "unterminated quoted field".to_string(),
        });
    }
    fields.push(current.trim().to_string());
    Ok(fields)
}

/// Streams a numeric CSV file with a header row from `path`.
pub fn load_csv(path: &Path) -> QregResult<CsvTable> {
    let file = File::open(path)?;
    load_csv_from_reader(BufReader::new(file))
}

/// Streams a numeric CSV table from any [`BufRead`] source.
pub fn load_csv_from_reader<R: BufRead>(mut reader: R) -> QregResult<CsvTable> {
    let mut line_buf = String::new();
    let mut line_num = 0_usize;

    // Read header (skipping leading empty lines)
    let headers = loop {
        line_buf.clear();
        let bytes = reader.read_line(&mut line_buf)?;
        if bytes == 0 {
            return Err(QregError::CsvParseError {
                line: 1,
                message: "CSV input is empty".to_string(),
            });
        }
        line_num += 1;
        let trimmed = strip_line_ending_and_bom(&line_buf, line_num == 1);
        if trimmed.trim().is_empty() {
            continue;
        }
        let cols = parse_csv_line(trimmed, line_num)?;
        if cols.is_empty() || cols.iter().all(|c| c.is_empty()) {
            return Err(QregError::CsvParseError {
                line: line_num,
                message: "CSV header row is empty".to_string(),
            });
        }
        break cols;
    };

    let ncols = headers.len();
    let mut rows = Vec::new();
    loop {
        line_buf.clear();
        let bytes = reader.read_line(&mut line_buf)?;
        if bytes == 0 {
            break;
        }
        line_num += 1;
        let trimmed = strip_line_ending_and_bom(&line_buf, false);
        if trimmed.trim().is_empty() {
            continue;
        }
        let mut values = Vec::with_capacity(ncols);
        if !trimmed.as_bytes().contains(&b'"') {
            for (col_idx, raw_part) in trimmed.split(',').enumerate() {
                if col_idx >= ncols {
                    values.push(0.0);
                    continue;
                }
                let raw = raw_part.trim();
                let val: f64 = raw.parse().map_err(|_| QregError::CsvParseError {
                    line: line_num,
                    message: format!(
                        "failed to parse numeric value '{}' in column {} ('{}')",
                        raw, col_idx, headers[col_idx]
                    ),
                })?;
                if !val.is_finite() {
                    return Err(QregError::CsvParseError {
                        line: line_num,
                        message: format!(
                            "non-finite numeric value '{}' in column {} ('{}')",
                            raw, col_idx, headers[col_idx]
                        ),
                    });
                }
                values.push(val);
            }
            if values.len() != ncols {
                return Err(QregError::CsvParseError {
                    line: line_num,
                    message: format!("expected {ncols} columns, got {}", values.len()),
                });
            }
        } else {
            let fields = parse_csv_line(trimmed, line_num)?;
            if fields.len() != ncols {
                return Err(QregError::CsvParseError {
                    line: line_num,
                    message: format!("expected {ncols} columns, got {}", fields.len()),
                });
            }
            for (col_idx, raw) in fields.iter().enumerate() {
                let val: f64 = raw.parse().map_err(|_| QregError::CsvParseError {
                    line: line_num,
                    message: format!(
                        "failed to parse numeric value '{}' in column {} ('{}')",
                        raw, col_idx, headers[col_idx]
                    ),
                })?;
                if !val.is_finite() {
                    return Err(QregError::CsvParseError {
                        line: line_num,
                        message: format!(
                            "non-finite numeric value '{}' in column {} ('{}')",
                            raw, col_idx, headers[col_idx]
                        ),
                    });
                }
                values.push(val);
            }
        }
        rows.push(values);
    }

    Ok(CsvTable { headers, rows })
}

/// Streams a mixed-type CSV file (`i64`, `f64`, or `String` cells) with a header row from `path`.
pub fn load_csv_typed(path: &Path) -> QregResult<TypedCsvTable> {
    let file = File::open(path)?;
    load_csv_typed_from_reader(BufReader::new(file))
}

/// Streams a mixed-type CSV table from any [`BufRead`] source.
pub fn load_csv_typed_from_reader<R: BufRead>(mut reader: R) -> QregResult<TypedCsvTable> {
    let mut line_buf = String::new();
    let mut line_num = 0_usize;

    let headers = loop {
        line_buf.clear();
        let bytes = reader.read_line(&mut line_buf)?;
        if bytes == 0 {
            return Err(QregError::CsvParseError {
                line: 1,
                message: "CSV input is empty".to_string(),
            });
        }
        line_num += 1;
        let trimmed = strip_line_ending_and_bom(&line_buf, line_num == 1);
        if trimmed.trim().is_empty() {
            continue;
        }
        break parse_csv_line(trimmed, line_num)?;
    };

    let ncols = headers.len();
    let mut rows = Vec::new();
    loop {
        line_buf.clear();
        let bytes = reader.read_line(&mut line_buf)?;
        if bytes == 0 {
            break;
        }
        line_num += 1;
        let trimmed = strip_line_ending_and_bom(&line_buf, false);
        if trimmed.trim().is_empty() {
            continue;
        }
        let mut cells = Vec::with_capacity(ncols);
        if !trimmed.as_bytes().contains(&b'"') {
            for raw_part in trimmed.split(',') {
                let raw = raw_part.trim();
                if let Ok(iv) = raw.parse::<i64>() {
                    cells.push(CsvCell::Int(iv));
                } else if let Ok(fv) = raw.parse::<f64>() {
                    if fv.is_finite() {
                        cells.push(CsvCell::Float(fv));
                    } else {
                        cells.push(CsvCell::Text(raw.to_string()));
                    }
                } else {
                    cells.push(CsvCell::Text(raw.to_string()));
                }
            }
            if cells.len() != ncols {
                return Err(QregError::CsvParseError {
                    line: line_num,
                    message: format!("expected {ncols} columns, got {}", cells.len()),
                });
            }
        } else {
            let fields = parse_csv_line(trimmed, line_num)?;
            if fields.len() != ncols {
                return Err(QregError::CsvParseError {
                    line: line_num,
                    message: format!("expected {ncols} columns, got {}", fields.len()),
                });
            }
            for raw in fields {
                if let Ok(iv) = raw.parse::<i64>() {
                    cells.push(CsvCell::Int(iv));
                } else if let Ok(fv) = raw.parse::<f64>() {
                    if fv.is_finite() {
                        cells.push(CsvCell::Float(fv));
                    } else {
                        cells.push(CsvCell::Text(raw));
                    }
                } else {
                    cells.push(CsvCell::Text(raw));
                }
            }
        }
        rows.push(cells);
    }

    Ok(TypedCsvTable { headers, rows })
}

/// Writes a [`CsvTable`] to `path` with full IEEE-754 precision via buffered streaming I/O.
pub fn write_csv(path: &Path, table: &CsvTable) -> QregResult<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    let ncols = table.headers.len();
    for (j, header) in table.headers.iter().enumerate() {
        if j > 0 {
            writer.write_all(b",")?;
        }
        write_csv_field(&mut writer, header)?;
    }
    writer.write_all(b"\n")?;

    for (r_idx, row) in table.rows.iter().enumerate() {
        if row.len() != ncols {
            return Err(QregError::DimensionMismatch {
                context: "write_csv (row width vs headers)",
                expected: ncols,
                got: row.len(),
            });
        }
        for (j, &val) in row.iter().enumerate() {
            if !val.is_finite() {
                return Err(QregError::NonFiniteInput {
                    context: "write_csv",
                    index: r_idx * ncols + j,
                });
            }
            if j > 0 {
                writer.write_all(b",")?;
            }
            write!(writer, "{val}")?;
        }
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    Ok(())
}

fn write_csv_field<W: Write>(writer: &mut W, field: &str) -> std::io::Result<()> {
    if field.contains(',') || field.contains('"') || field.contains('\n') || field.contains('\r') {
        writer.write_all(b"\"")?;
        for ch in field.chars() {
            if ch == '"' {
                writer.write_all(b"\"\"")?;
            } else {
                let mut buf = [0_u8; 4];
                writer.write_all(ch.encode_utf8(&mut buf).as_bytes())?;
            }
        }
        writer.write_all(b"\"")
    } else {
        writer.write_all(field.as_bytes())
    }
}

fn strip_line_ending_and_bom(s: &str, strip_bom: bool) -> &str {
    let s = s.trim_end_matches(&['\r', '\n'][..]);
    if strip_bom {
        s.strip_prefix('\u{FEFF}').unwrap_or(s)
    } else {
        s
    }
}

/// Minimal zero-dependency JSON value tree for structured CLI and benchmark reporting.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON IEEE-754 floating-point number (non-finite values serialize as `null`).
    Number(f64),
    /// JSON string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// Ordered JSON object entries.
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Serializes this value into a compact RFC 8259 JSON string.
    pub fn to_json_compact(&self) -> String {
        let mut out = String::new();
        self.write_compact(&mut out);
        out
    }

    /// Serializes this value into an indented, human-readable JSON string.
    pub fn to_json_pretty(&self) -> String {
        let mut out = String::new();
        self.write_pretty(&mut out, 0);
        out
    }

    fn write_compact(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Number(x) => {
                if x.is_finite() {
                    out.push_str(&format!("{x}"));
                } else {
                    out.push_str("null");
                }
            }
            Self::String(s) => write_escaped_str(out, s),
            Self::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_compact(out);
                }
                out.push(']');
            }
            Self::Object(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_str(out, k);
                    out.push(':');
                    v.write_compact(out);
                }
                out.push('}');
            }
        }
    }

    fn write_pretty(&self, out: &mut String, indent: usize) {
        match self {
            Self::Array(items) if !items.is_empty() => {
                out.push_str("[\n");
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                    }
                    push_indent(out, indent + 2);
                    item.write_pretty(out, indent + 2);
                }
                out.push('\n');
                push_indent(out, indent);
                out.push(']');
            }
            Self::Object(entries) if !entries.is_empty() => {
                out.push_str("{\n");
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                    }
                    push_indent(out, indent + 2);
                    write_escaped_str(out, k);
                    out.push_str(": ");
                    v.write_pretty(out, indent + 2);
                }
                out.push('\n');
                push_indent(out, indent);
                out.push('}');
            }
            _ => self.write_compact(out),
        }
    }
}

fn push_indent(out: &mut String, spaces: usize) {
    for _ in 0..spaces {
        out.push(' ');
    }
}

fn write_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

impl JsonValue {
    /// Parses an RFC 8259 JSON string into a [`JsonValue`] tree with zero external dependencies.
    pub fn parse(input: &str) -> QregResult<Self> {
        let mut parser = JsonParser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        let val = parser.parse_value()?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(QregError::InvalidParameter {
                name: "json",
                reason: format!("unexpected trailing characters at byte {}", parser.pos),
            });
        }
        Ok(val)
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> QregResult<JsonValue> {
        self.skip_ws();
        let b = self.peek().ok_or_else(|| QregError::InvalidParameter {
            name: "json",
            reason: "unexpected end of JSON input".to_string(),
        })?;
        match b {
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'"' => Ok(JsonValue::String(self.parse_string()?)),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(QregError::InvalidParameter {
                name: "json",
                reason: format!("unexpected JSON token '{}' at byte {}", b as char, self.pos),
            }),
        }
    }

    fn parse_literal(&mut self, expected: &[u8], out: JsonValue) -> QregResult<JsonValue> {
        if self.bytes.get(self.pos..self.pos + expected.len()) == Some(expected) {
            self.pos += expected.len();
            Ok(out)
        } else {
            Err(QregError::InvalidParameter {
                name: "json",
                reason: format!("invalid JSON literal at byte {}", self.pos),
            })
        }
    }

    fn parse_string(&mut self) -> QregResult<String> {
        self.pos += 1; // opening quote
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| QregError::InvalidParameter {
                        name: "json",
                        reason: "unterminated escape sequence in JSON string".to_string(),
                    })?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex_bytes =
                            self.bytes.get(self.pos..self.pos + 4).ok_or_else(|| {
                                QregError::InvalidParameter {
                                    name: "json",
                                    reason: "incomplete \\uXXXX escape in JSON string".to_string(),
                                }
                            })?;
                        let hex_str = std::str::from_utf8(hex_bytes).map_err(|_| {
                            QregError::InvalidParameter {
                                name: "json",
                                reason: "invalid UTF-8 in \\uXXXX escape".to_string(),
                            }
                        })?;
                        let code = u32::from_str_radix(hex_str, 16).map_err(|_| {
                            QregError::InvalidParameter {
                                name: "json",
                                reason: format!("invalid hex digits '{hex_str}' in \\u escape"),
                            }
                        })?;
                        let ch =
                            char::from_u32(code).ok_or_else(|| QregError::InvalidParameter {
                                name: "json",
                                reason: format!("invalid Unicode scalar value U+{code:04X}"),
                            })?;
                        out.push(ch);
                        self.pos += 4;
                    }
                    other => {
                        return Err(QregError::InvalidParameter {
                            name: "json",
                            reason: format!("unknown escape '\\{}' in JSON string", other as char),
                        })
                    }
                }
            } else {
                let rem = std::str::from_utf8(&self.bytes[self.pos..]).map_err(|_| {
                    QregError::InvalidParameter {
                        name: "json",
                        reason: "invalid UTF-8 inside JSON string".to_string(),
                    }
                })?;
                if let Some(ch) = rem.chars().next() {
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err(QregError::InvalidParameter {
            name: "json",
            reason: "unterminated JSON string".to_string(),
        })
    }

    fn parse_number(&mut self) -> QregResult<JsonValue> {
        let start = self.pos;
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| {
            QregError::InvalidParameter {
                name: "json",
                reason: "invalid UTF-8 in JSON number".to_string(),
            }
        })?;
        let val: f64 = raw.parse().map_err(|_| QregError::InvalidParameter {
            name: "json",
            reason: format!("invalid JSON number '{raw}'"),
        })?;
        if !val.is_finite() {
            return Err(QregError::NonFiniteInput {
                context: "JsonValue::parse",
                index: start,
            });
        }
        Ok(JsonValue::Number(val))
    }

    fn parse_array(&mut self) -> QregResult<JsonValue> {
        self.pos += 1;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(QregError::InvalidParameter {
                        name: "json",
                        reason: format!("expected ',' or ']' in JSON array at byte {}", self.pos),
                    })
                }
            }
        }
    }

    fn parse_object(&mut self) -> QregResult<JsonValue> {
        self.pos += 1;
        self.skip_ws();
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(QregError::InvalidParameter {
                    name: "json",
                    reason: format!("expected string key in JSON object at byte {}", self.pos),
                });
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(QregError::InvalidParameter {
                    name: "json",
                    reason: format!("expected ':' after JSON object key at byte {}", self.pos),
                });
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(entries));
                }
                _ => {
                    return Err(QregError::InvalidParameter {
                        name: "json",
                        reason: format!("expected ',' or '}}' in JSON object at byte {}", self.pos),
                    })
                }
            }
        }
    }
}
