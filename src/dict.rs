//! Stage 1 & Stage 2 zero-false-positive Front-Coded Sorted Block tables (`FCD1` and `FCH1`).
//! Zero external dependencies, zero heap allocations per lookup, O(log(N/B) + B) exact search.

use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HomographEntry {
    pub cand_mask: u16,
    pub prior_v: u8,
}

#[derive(Clone, Debug)]
pub struct ExceptionTable {
    block_size: usize,
    num_entries: usize,
    block_offsets: Vec<u32>,
    payload: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct HomographTable {
    block_size: usize,
    num_entries: usize,
    block_offsets: Vec<u32>,
    payload: Vec<u8>,
}

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, String> {
    let b = buf
        .get(off..off + 2)
        .ok_or_else(|| "unexpected EOF reading u16".to_string())?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, String> {
    let b = buf
        .get(off..off + 4)
        .ok_or_else(|| "unexpected EOF reading u32".to_string())?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn parse_fc_header(
    bytes: &[u8],
    expected_magic: &[u8; 4],
) -> Result<(usize, usize, Vec<u32>, Vec<u8>), String> {
    if bytes.len() < 16 {
        return Err("front-coded table too short".to_string());
    }
    if &bytes[0..4] != expected_magic {
        return Err(format!(
            "bad front-coded magic: expected {:?}, got {:?}",
            expected_magic,
            &bytes[0..4]
        ));
    }
    let block_size = read_u16_le(bytes, 4)? as usize;
    let _flags = read_u16_le(bytes, 6)?;
    let num_entries = read_u32_le(bytes, 8)? as usize;
    let num_blocks = read_u32_le(bytes, 12)? as usize;
    if block_size == 0 {
        return Err("front-coded block_size must be > 0".to_string());
    }
    let offsets_end = 16usize
        .checked_add(num_blocks.checked_mul(4).ok_or("block_offsets overflow")?)
        .ok_or("header overflow")?;
    if offsets_end > bytes.len() {
        return Err("front-coded block offsets truncated".to_string());
    }
    let mut block_offsets = Vec::with_capacity(num_blocks);
    for i in 0..num_blocks {
        block_offsets.push(read_u32_le(bytes, 16 + i * 4)?);
    }
    let payload = bytes[offsets_end..].to_vec();
    Ok((block_size, num_entries, block_offsets, payload))
}

impl ExceptionTable {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let (block_size, num_entries, block_offsets, payload) = parse_fc_header(bytes, b"FCD1")?;
        Ok(Self {
            block_size,
            num_entries,
            block_offsets,
            payload,
        })
    }

    pub fn len(&self) -> usize {
        self.num_entries
    }

    pub fn is_empty(&self) -> bool {
        self.num_entries == 0
    }

    /// Exact zero-false-positive lookup. Returns `Some(vowel_idx)` iff `word` is present.
    pub fn get(&self, word: &str) -> Option<u8> {
        let key = word.as_bytes();
        let nb = self.block_offsets.len();
        if nb == 0 || key.is_empty() || key.len() > 255 {
            return None;
        }
        // Binary search over block first-keys (entry 0 always has common_prefix == 0)
        let mut lo = 0usize;
        let mut hi = nb;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let off = self.block_offsets[mid] as usize;
            let suf_len = *self.payload.get(off + 1)? as usize;
            let first_key = self.payload.get(off + 3..off + 3 + suf_len)?;
            match first_key.cmp(key) {
                Ordering::Less => lo = mid + 1,
                Ordering::Equal => return Some(self.payload[off + 2]),
                Ordering::Greater => hi = mid,
            }
        }
        if lo == 0 {
            return None;
        }
        let block_idx = lo - 1;
        let mut pos = self.block_offsets[block_idx] as usize;
        let end = if block_idx + 1 < nb {
            self.block_offsets[block_idx + 1] as usize
        } else {
            self.payload.len()
        };

        let mut cur = [0u8; 256];
        let mut cur_len = 0usize;
        let mut count = 0usize;
        while pos < end && count < self.block_size {
            if pos + 3 > end {
                break;
            }
            let cp = self.payload[pos] as usize;
            let suf_len = self.payload[pos + 1] as usize;
            let val = self.payload[pos + 2];
            pos += 3;
            if cp > cur_len || cp + suf_len > 256 || pos + suf_len > end {
                break;
            }
            cur[cp..cp + suf_len].copy_from_slice(&self.payload[pos..pos + suf_len]);
            cur_len = cp + suf_len;
            pos += suf_len;
            count += 1;

            match cur[..cur_len].cmp(key) {
                Ordering::Equal => return Some(val),
                Ordering::Greater => return None,
                Ordering::Less => {}
            }
        }
        None
    }
}

impl HomographTable {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let (block_size, num_entries, block_offsets, payload) = parse_fc_header(bytes, b"FCH1")?;
        Ok(Self {
            block_size,
            num_entries,
            block_offsets,
            payload,
        })
    }

    pub fn len(&self) -> usize {
        self.num_entries
    }

    pub fn is_empty(&self) -> bool {
        self.num_entries == 0
    }

    /// Exact lookup for homograph candidate bitmask + frequency prior vowel index.
    pub fn get(&self, word: &str) -> Option<HomographEntry> {
        let key = word.as_bytes();
        let nb = self.block_offsets.len();
        if nb == 0 || key.is_empty() || key.len() > 255 {
            return None;
        }
        let mut lo = 0usize;
        let mut hi = nb;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let off = self.block_offsets[mid] as usize;
            let suf_len = *self.payload.get(off + 1)? as usize;
            let first_key = self.payload.get(off + 5..off + 5 + suf_len)?;
            match first_key.cmp(key) {
                Ordering::Less => lo = mid + 1,
                Ordering::Equal => {
                    let mask = u16::from_le_bytes([self.payload[off + 2], self.payload[off + 3]]);
                    let prior = self.payload[off + 4];
                    return Some(HomographEntry {
                        cand_mask: mask,
                        prior_v: prior,
                    });
                }
                Ordering::Greater => hi = mid,
            }
        }
        if lo == 0 {
            return None;
        }
        let block_idx = lo - 1;
        let mut pos = self.block_offsets[block_idx] as usize;
        let end = if block_idx + 1 < nb {
            self.block_offsets[block_idx + 1] as usize
        } else {
            self.payload.len()
        };

        let mut cur = [0u8; 256];
        let mut cur_len = 0usize;
        let mut count = 0usize;
        while pos < end && count < self.block_size {
            if pos + 5 > end {
                break;
            }
            let cp = self.payload[pos] as usize;
            let suf_len = self.payload[pos + 1] as usize;
            let mask = u16::from_le_bytes([self.payload[pos + 2], self.payload[pos + 3]]);
            let prior = self.payload[pos + 4];
            pos += 5;
            if cp > cur_len || cp + suf_len > 256 || pos + suf_len > end {
                break;
            }
            cur[cp..cp + suf_len].copy_from_slice(&self.payload[pos..pos + suf_len]);
            cur_len = cp + suf_len;
            pos += suf_len;
            count += 1;

            match cur[..cur_len].cmp(key) {
                Ordering::Equal => {
                    return Some(HomographEntry {
                        cand_mask: mask,
                        prior_v: prior,
                    })
                }
                Ordering::Greater => return None,
                Ordering::Less => {}
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_fcd1(entries: &[(&str, u8)], block_size: usize) -> Vec<u8> {
        let mut sorted: Vec<(&[u8], u8)> = entries.iter().map(|&(k, v)| (k.as_bytes(), v)).collect();
        sorted.sort_by_key(|x| x.0);
        let mut offsets = Vec::new();
        let mut payload = Vec::new();
        for chunk in sorted.chunks(block_size) {
            offsets.push(payload.len() as u32);
            let mut prev: &[u8] = &[];
            for (j, &(wb, val)) in chunk.iter().enumerate() {
                let mut cp = 0usize;
                if j > 0 {
                    while cp < prev.len() && cp < wb.len() && cp < 255 && prev[cp] == wb[cp] {
                        cp += 1;
                    }
                }
                let suf = &wb[cp..];
                payload.push(cp as u8);
                payload.push(suf.len() as u8);
                payload.push(val);
                payload.extend_from_slice(suf);
                prev = wb;
            }
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"FCD1");
        out.extend_from_slice(&(block_size as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(sorted.len() as u32).to_le_bytes());
        out.extend_from_slice(&(offsets.len() as u32).to_le_bytes());
        for off in offsets {
            out.extend_from_slice(&off.to_le_bytes());
        }
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn fcd1_exact_lookup_and_zero_false_positives() {
        let data = [
            ("автомобіль", 3),
            ("апельсин", 2),
            ("береза", 1),
            ("будинок", 1),
            ("вікно", 1),
            ("голова", 2),
            ("дерево", 0),
            ("замок", 0),
            ("наприкінці", 3),
            ("україна", 2),
        ];
        let raw = build_fcd1(&data, 3);
        let tbl = ExceptionTable::from_bytes(&raw).unwrap();
        assert_eq!(tbl.len(), data.len());
        for &(k, v) in &data {
            assert_eq!(tbl.get(k), Some(v), "missing key {k}");
        }
        for oov in ["а", "автомобілі", "березка", "д'артаньян", "яблуко", "ґанок"] {
            assert_eq!(tbl.get(oov), None, "false positive on OOV {oov}");
        }
    }
}
