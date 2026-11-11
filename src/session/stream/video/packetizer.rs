use aes_gcm::{
	Aes128Gcm, Key, Nonce,
	aead::{AeadInPlace, KeyInit},
};
use fec_rs::ReedSolomon;
use std::collections::{HashMap, hash_map::Entry};
use std::time::Instant;

use crate::session::SessionKeysReceiver;

use crate::session::stream::video::pyrowave_framing::RecordLayout;
use crate::session::stream::video::shard_batch::{ShardBatch, ShardBuf};

/// Maximum allowed number of shards in the encoder (data + parity).
pub(crate) const MAX_SHARDS: usize = 255;

const NV_VIDEO_PACKET_SIZE: usize = 16;
const RTP_HEADER_SIZE: usize = 12;
const PADDING_SIZE: usize = 4;
/// Byte offset where the NvVideoPacket starts within a shard.
const NV_PACKET_OFFSET: usize = RTP_HEADER_SIZE + PADDING_SIZE;
/// Byte offset where the payload starts within a shard.
const PAYLOAD_OFFSET: usize = NV_PACKET_OFFSET + NV_VIDEO_PACKET_SIZE;

/// Size of the per-shard encryption prefix: iv(12) + frameNumber(4) + tag(16).
const ENC_PREFIX_SIZE: usize = 12 + 4 + 16;

/// Two-bit current and last block indices in `multiFecBlocks`.
const MAX_FEC_BLOCKS: usize = 4;
/// Ten-bit data count in `fecInfo`; zero does not represent 1024.
const MAX_DATA_SHARDS_PER_BLOCK: usize = 1023;

/// Choose the wire percentage first: Moonlight derives parity as
/// ceil(data * percentage / 100). Some counts cannot be expressed by an
/// eight-bit percentage, so the client minimum is bounded by both limits.
fn fec_parameters(data_shards: usize, percentage: u8, minimum: u32) -> (usize, usize) {
	let max_parity = MAX_SHARDS.saturating_sub(data_shards);
	let minimum = (minimum as usize).min(max_parity);
	let minimum_percentage = if minimum == 0 {
		0
	} else {
		(minimum - 1) * 100 / data_shards + 1
	};
	let max_percentage = (max_parity * 100 / data_shards).min(u8::MAX as usize);
	let percentage = (percentage as usize).max(minimum_percentage).min(max_percentage);
	((data_shards * percentage).div_ceil(100), percentage)
}

/// One FEC block: data shards `[start, end)` and their parity. Clients derive
/// the parity count as `ceil(data * fec_percentage / 100)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BlockPlan {
	start: usize,
	end: usize,
	parity: usize,
	fec_percentage: usize,
}

/// Blocks for a frame whose every packet is protected, or `None` if it has
/// more packets than the wire can describe.
///
/// As few blocks as the percentage allows, split evenly so every block
/// gets the same protection (RFC 5052, section 9.1). A frame that needs
/// more than four blocks gets four larger ones, each with the parity that
/// still fits, and none once a block is too large for any.
fn plan_coded_blocks(nr_data_shards: usize, fec_percentage: u8, minimum_fec_packets: u32) -> Option<Vec<BlockPlan>> {
	if nr_data_shards > MAX_FEC_BLOCKS * MAX_DATA_SHARDS_PER_BLOCK {
		return None;
	}
	let data_shards_per_block = MAX_SHARDS * 100 / (100 + fec_percentage as usize);
	let nr_blocks = nr_data_shards.div_ceil(data_shards_per_block).min(MAX_FEC_BLOCKS);
	let (shards_per_block, larger_blocks) = (nr_data_shards / nr_blocks, nr_data_shards % nr_blocks);
	let blocks = (0..nr_blocks).map(|block_index| {
		let start = block_index * shards_per_block + block_index.min(larger_blocks);
		let end = start + shards_per_block + usize::from(block_index < larger_blocks);
		let (parity, fec_percentage) = fec_parameters(end - start, fec_percentage, minimum_fec_packets);
		BlockPlan {
			start,
			end,
			parity,
			fec_percentage,
		}
	});
	Some(blocks.collect())
}

/// Blocks for a PyroWave frame, or `None` if it has more packets than the wire
/// can describe.
///
/// Only the leading `critical_packets` carry parity, as block 0. A client that
/// loses any other packet decodes the frame without the records it carried.
fn plan_pyrowave_blocks(
	nr_data_shards: usize,
	critical_packets: usize,
	fec_percentage: u8,
	minimum_fec_packets: u32,
) -> Option<Vec<BlockPlan>> {
	let critical = critical_packets.min(nr_data_shards);
	let (parity, critical_percentage) = if critical > 0 && fec_percentage > 0 {
		fec_parameters(critical, fec_percentage, minimum_fec_packets)
	} else {
		(0, 0)
	};
	let mut plan = Vec::with_capacity(MAX_FEC_BLOCKS);
	let mut start = 0;
	if parity > 0 {
		plan.push(BlockPlan {
			start,
			end: critical,
			parity,
			fec_percentage: critical_percentage,
		});
		start = critical;
	}

	// Blocks without parity keep the usual size while that fits, and grow up
	// to the wire limit when it doesn't.
	let blocks_left = MAX_FEC_BLOCKS - plan.len();
	let shards_per_block = (nr_data_shards - start).div_ceil(blocks_left).max(MAX_SHARDS);
	if shards_per_block > MAX_DATA_SHARDS_PER_BLOCK {
		return None;
	}
	while start < nr_data_shards {
		let end = (start + shards_per_block).min(nr_data_shards);
		plan.push(BlockPlan {
			start,
			end,
			parity: 0,
			fec_percentage: 0,
		});
		start = end;
	}
	Some(plan)
}

#[repr(u8)]
enum RtpFlag {
	ContainsPicData = 0x1,
	EndOfFrame = 0x2,
	StartOfFrame = 0x4,
}

/// The frame types of the video frame header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FrameType {
	Predicted = 1,
	Key = 2,
	/// The first frame after a reference frame invalidation: the client drops frames
	/// until it receives one.
	Recovery = 5,
}

/// `extraFlags` bit: the payload's frame data starts with a PyroWave record.
const EXTRA_FLAG_PYROWAVE_RECORD_START: u8 = 0x80;

#[derive(Debug)]
#[repr(C)]
struct VideoFrameHeader {
	header_type: u8,
	frame_processing_latency: u16,
	frame_type: u8,
	last_payload_len: u16,
	/// How many leading packets hold a PyroWave frame's critical records. Zero
	/// for other codecs, whose clients read these bytes as part of the length.
	pyrowave_critical_packets: u16,
}

pub(crate) const VIDEO_FRAME_HEADER_SIZE: usize = 8;

impl VideoFrameHeader {
	fn serialize(&self, buffer: &mut [u8]) {
		buffer[0] = self.header_type;
		buffer[1..3].copy_from_slice(&self.frame_processing_latency.to_le_bytes());
		buffer[3] = self.frame_type;
		buffer[4..6].copy_from_slice(&self.last_payload_len.to_le_bytes());
		buffer[6..8].copy_from_slice(&self.pyrowave_critical_packets.to_le_bytes());
	}
}

/// Write an RTP header directly into a byte slice at offset 0.
fn write_rtp_header(buf: &mut [u8], sequence_number: u16, timestamp: u32) {
	buf[0] = 0x90;
	buf[1] = 0; // packet_type
	buf[2..4].copy_from_slice(&sequence_number.to_be_bytes());
	buf[4..8].copy_from_slice(&timestamp.to_be_bytes());
	buf[8..12].copy_from_slice(&0u32.to_be_bytes()); // ssrc
}

/// Write an NvVideoPacket directly into a byte slice.
fn write_nv_video_packet(
	buf: &mut [u8],
	stream_packet_index: u32,
	frame_index: u32,
	flags: u8,
	extra_flags: u8,
	multi_fec_blocks: u8,
	fec_info: u32,
) {
	buf[0..4].copy_from_slice(&stream_packet_index.to_le_bytes());
	buf[4..8].copy_from_slice(&frame_index.to_le_bytes());
	buf[8] = flags;
	buf[9] = extra_flags;
	buf[10] = 0x10; // multi_fec_flags
	buf[11] = multi_fec_blocks;
	buf[12..16].copy_from_slice(&fec_info.to_le_bytes());
}

/// Copy bytes from the logical [header ++ encoded_data] stream into a
/// destination slice, without materializing the concatenation.
fn copy_header_and_data(
	dst: &mut [u8],
	header: &[u8; VIDEO_FRAME_HEADER_SIZE],
	encoded_data: &[u8],
	offset: usize,
	len: usize,
) {
	let total = VIDEO_FRAME_HEADER_SIZE + encoded_data.len();
	let end = (offset + len).min(total);
	let mut written = 0;

	if offset < VIDEO_FRAME_HEADER_SIZE {
		let header_end = VIDEO_FRAME_HEADER_SIZE.min(end);
		let n = header_end - offset;
		dst[written..written + n].copy_from_slice(&header[offset..header_end]);
		written += n;
		if end > VIDEO_FRAME_HEADER_SIZE {
			let n = end - VIDEO_FRAME_HEADER_SIZE;
			dst[written..written + n].copy_from_slice(&encoded_data[..n]);
		}
	} else {
		let data_start = offset - VIDEO_FRAME_HEADER_SIZE;
		let data_end = end - VIDEO_FRAME_HEADER_SIZE;
		let n = data_end - data_start;
		dst[written..written + n].copy_from_slice(&encoded_data[data_start..data_end]);
	}
}

pub(crate) struct Packetizer {
	fec_encoders: HashMap<(usize, usize), ReedSolomon>,
	/// Watch channel for encryption keys — read eagerly per `packetize()` call.
	keys_rx: SessionKeysReceiver,
	/// Whether video encryption is enabled by the client.
	encrypt: bool,
	/// AES-128-GCM cipher for video encryption, `None` when disabled or uninitialized.
	cipher: Option<Aes128Gcm>,
	/// Last seen `remote_input_key_id` — used to detect key rotation.
	last_key_id: i64,
	/// Monotonically increasing IV counter (one increment per encrypted shard).
	gcm_iv_counter: u64,
}

impl Packetizer {
	pub fn new(encrypt: bool, keys_rx: SessionKeysReceiver) -> Self {
		Self {
			fec_encoders: HashMap::new(),
			keys_rx,
			encrypt,
			cipher: None,
			last_key_id: i64::MIN,
			gcm_iv_counter: 0,
		}
	}

	/// Update the cipher if the encryption key has rotated.
	/// Called eagerly at the start of each `packetize()` call.
	fn maybe_update_cipher(&mut self) {
		if !self.encrypt {
			return;
		}
		let keys = &*self.keys_rx.borrow();
		if keys.remote_input_key_id == self.last_key_id {
			return;
		}
		self.last_key_id = keys.remote_input_key_id;
		if keys.remote_input_key.len() != 16 {
			tracing::error!(
				"Video encryption key must be exactly 16 bytes, got {}",
				keys.remote_input_key.len()
			);
			self.cipher = None;
			return;
		}
		let key = Key::<Aes128Gcm>::from_slice(&keys.remote_input_key);
		self.cipher = Some(Aes128Gcm::new(key));
		self.gcm_iv_counter = 0;
		tracing::debug!("Video encryption cipher updated for key_id={}", self.last_key_id);
	}

	/// Pre-create FEC encoders for all possible block sizes to avoid
	/// expensive ReedSolomon matrix construction during frame processing.
	/// Frames that need more than four blocks have larger blocks with less
	/// parity, so every size that can carry parity is covered.
	pub fn warm_up(&mut self, fec_percentage: u8, minimum_fec_packets: u32) {
		for nr_data_shards in 1..MAX_SHARDS {
			let (nr_parity_shards, _) = fec_parameters(nr_data_shards, fec_percentage, minimum_fec_packets);
			if nr_parity_shards > 0 {
				let _ = self.get_fec_encoder(nr_data_shards, nr_parity_shards);
			}
		}

		tracing::debug!("FEC encoder cache warmed with {} entries.", self.fec_encoders.len());
	}

	/// The bytes each packet of this size carries after its NV video header.
	pub fn payload_size(requested_packet_size: usize) -> usize {
		requested_packet_size - NV_VIDEO_PACKET_SIZE
	}

	/// The largest PyroWave frame, in bytes, that four FEC blocks carry at this
	/// packet size. Protected critical packets take a block of their own, which
	/// this counts as lost to the rest of the frame.
	pub fn pyrowave_frame_capacity(requested_packet_size: usize, critical_fec: bool) -> usize {
		let blocks = MAX_FEC_BLOCKS - usize::from(critical_fec);
		blocks * MAX_DATA_SHARDS_PER_BLOCK * Self::payload_size(requested_packet_size) - VIDEO_FRAME_HEADER_SIZE
	}

	/// Packetize an encoded frame into a batch of network-ready shards.
	///
	/// `records` is the layout of a PyroWave frame, whose packets say where its
	/// records start and are protected by FEC only where they are critical.
	///
	/// Returns a `ShardBatch` containing all data + parity shards packed
	/// contiguously in a single allocation per block.
	#[allow(clippy::too_many_arguments)]
	pub fn packetize(
		&mut self,
		encoded_data: &[u8],
		frame_type: FrameType,
		records: Option<&RecordLayout>,
		requested_packet_size: usize,
		minimum_fec_packets: u32,
		fec_percentage: u8,
		frame_number: u32,
		sequence_number: &mut u32,
		rtp_timestamp: u32,
		frame_processing_latency: u16,
	) -> Result<ShardBatch, ()> {
		// Eagerly read current encryption key and update cipher if rotated.
		self.maybe_update_cipher();

		tracing::trace!(
			"Packetizing frame {}, size={}, type={:?}",
			frame_number,
			encoded_data.len(),
			frame_type
		);

		let requested_shard_payload_size = Self::payload_size(requested_packet_size);
		let packet_data_len = VIDEO_FRAME_HEADER_SIZE + encoded_data.len();
		let last_shard_size = packet_data_len % requested_shard_payload_size;
		let last_shard_size = if last_shard_size == 0 {
			requested_shard_payload_size
		} else {
			last_shard_size
		};

		let video_frame_header = VideoFrameHeader {
			header_type: 0x01,
			frame_processing_latency,
			frame_type: frame_type as u8,
			last_payload_len: last_shard_size as u16,
			pyrowave_critical_packets: records.map_or(0, |records| records.critical_packets),
		};

		let mut header_bytes = [0u8; VIDEO_FRAME_HEADER_SIZE];
		video_frame_header.serialize(&mut header_bytes);

		// The total size of a shard (RTP + padding + NvVideoPacket + payload).
		let requested_shard_size = PAYLOAD_OFFSET + requested_shard_payload_size;

		// When encryption is enabled, reserve space for the per-shard prefix.
		let prefix_size = if self.cipher.is_some() { ENC_PREFIX_SIZE } else { 0 };

		let nr_data_shards = packet_data_len.div_ceil(requested_shard_payload_size);
		assert!(nr_data_shards != 0);
		let plan = match records {
			Some(records) => plan_pyrowave_blocks(
				nr_data_shards,
				records.critical_packets.into(),
				fec_percentage,
				minimum_fec_packets,
			),
			None => plan_coded_blocks(nr_data_shards, fec_percentage, minimum_fec_packets),
		};
		let Some(plan) = plan else {
			tracing::warn!("Encoded frame {frame_number} needs {nr_data_shards} packets, exceeding the wire limit.");
			return Err(());
		};
		let record_starts = records.map_or(&[][..], |records| &records.record_starts);
		// Last block occupies bits 6-7, current block bits 4-5.
		let last_block_index = (plan.len() as u8 - 1) << 6;

		tracing::trace!("Sending {} blocks of video data.", plan.len());

		// Accumulate all blocks into a single batch.
		let mut all_shards = ShardBatch::empty();

		let mut total_alloc_us = 0u128;
		let mut total_data_write_us = 0u128;
		let mut total_fec_encoder_us = 0u128;
		let mut total_fec_compute_us = 0u128;
		let mut total_fec_headers_us = 0u128;
		let mut total_extend_us = 0u128;

		for (block_index, block) in plan.iter().enumerate() {
			let BlockPlan {
				start,
				end,
				parity: nr_parity_shards,
				fec_percentage,
			} = *block;

			let nr_data_shards = end - start;
			assert!(nr_data_shards != 0);

			let t_fec_encoder = Instant::now();
			let encoder = if nr_parity_shards > 0 {
				Some(self.get_fec_encoder(nr_data_shards, nr_parity_shards)?)
			} else {
				None
			};
			total_fec_encoder_us += t_fec_encoder.elapsed().as_micros();

			tracing::trace!(
				"Sending block {block_index} with {nr_data_shards} data shards and {nr_parity_shards} parity shards."
			);

			// Single allocation for all shards in this block (data + parity), zeroed.
			let total_shards = nr_data_shards + nr_parity_shards;
			let t_alloc = Instant::now();
			let mut shard_buf = ShardBuf::new(total_shards, requested_shard_size, prefix_size);
			total_alloc_us += t_alloc.elapsed().as_micros();

			let t_data_write = Instant::now();

			// Write data shards directly into the flat buffer.
			for (block_shard_index, data_shard_index) in (start..end).enumerate() {
				let payload_start = data_shard_index * requested_shard_payload_size;
				let payload_len = requested_shard_payload_size.min(packet_data_len - payload_start);

				let shard = shard_buf.shard_mut(block_shard_index);

				// Write RTP header.
				write_rtp_header(shard, *sequence_number as u16, rtp_timestamp);

				// Padding (4 bytes of zeros) is already zeroed.

				// Write NvVideoPacket header.
				let mut flags = RtpFlag::ContainsPicData as u8;
				if block_shard_index == 0 {
					flags |= RtpFlag::StartOfFrame as u8;
				}
				if block_shard_index == nr_data_shards - 1 {
					flags |= RtpFlag::EndOfFrame as u8;
				}
				write_nv_video_packet(
					&mut shard[NV_PACKET_OFFSET..NV_PACKET_OFFSET + NV_VIDEO_PACKET_SIZE],
					*sequence_number << 8,
					frame_number,
					flags,
					if record_starts.get(data_shard_index).copied().unwrap_or(false) {
						EXTRA_FLAG_PYROWAVE_RECORD_START
					} else {
						0
					},
					((block_index as u8) << 4) | last_block_index,
					(block_shard_index << 12 | nr_data_shards << 22 | fec_percentage << 4) as u32,
				);

				// Copy payload from [header ++ encoded_data].
				copy_header_and_data(
					&mut shard[PAYLOAD_OFFSET..],
					&header_bytes,
					encoded_data,
					payload_start,
					payload_len,
				);

				// Remaining bytes are already zero (padding for undersized last shard).

				*sequence_number += 1;
			}

			// Parity shards are already zeroed from ShardBuf::new().

			total_data_write_us += t_data_write.elapsed().as_micros();

			if let Some(encoder) = encoder {
				// Create FEC-compatible slice views into the flat buffer.
				let mut fec_slices = shard_buf.as_fec_slices();

				let t_fec_compute = Instant::now();

				encoder
					.encode(&mut fec_slices)
					.map_err(|e| tracing::warn!("Failed to encode packet as FEC shards: {e}"))?;

				total_fec_compute_us += t_fec_compute.elapsed().as_micros();

				let t_fec_headers = Instant::now();

				// Write headers for parity shards. FEC overwrites the entire shard
				// content, so we patch the fields Moonlight needs afterward.
				for block_shard_index in 0..nr_parity_shards {
					let shard = shard_buf.shard_mut(nr_data_shards + block_shard_index);

					// RTP header.
					shard[0] = 0x90;
					shard[1] = 0; // packet_type
					shard[2..4].copy_from_slice(&(*sequence_number as u16).to_be_bytes());

					// NvVideoPacket fields that Moonlight needs.
					let nv = &mut shard[NV_PACKET_OFFSET..NV_PACKET_OFFSET + NV_VIDEO_PACKET_SIZE];
					nv[4..8].copy_from_slice(&frame_number.to_le_bytes()); // frame_index
					nv[11] = ((block_index as u8) << 4) | last_block_index; // multi_fec_blocks
					let fec_info = ((nr_data_shards + block_shard_index) << 12
						| nr_data_shards << 22
						| fec_percentage << 4) as u32;
					nv[12..16].copy_from_slice(&fec_info.to_le_bytes()); // fec_info

					*sequence_number += 1;
				}

				total_fec_headers_us += t_fec_headers.elapsed().as_micros();
			}

			// Encrypt each shard if video encryption is enabled.
			if let Some(cipher) = &self.cipher {
				for shard_index in 0..total_shards {
					// Build the 12-byte IV: bytes 0..8 = counter (LE), byte 11 = 'V'.
					let mut iv = [0u8; 12];
					iv[..8].copy_from_slice(&self.gcm_iv_counter.to_le_bytes());
					iv[11] = b'V';
					self.gcm_iv_counter += 1;

					let nonce = Nonce::from_slice(&iv);

					// Encrypt the shard data in-place, returning a detached 16-byte tag.
					let shard_data = shard_buf.shard_mut(shard_index);
					let tag = cipher
						.encrypt_in_place_detached(nonce, b"", shard_data)
						.map_err(|e| tracing::warn!("Failed to encrypt video shard: {e}"))?;

					// Fill the encryption prefix: iv(12) + frameNumber(4) + tag(16).
					let prefix = shard_buf.prefix_mut(shard_index);
					prefix[..12].copy_from_slice(&iv);
					prefix[12..16].copy_from_slice(&frame_number.to_le_bytes());
					prefix[16..32].copy_from_slice(&tag);
				}
			}

			let t_extend = Instant::now();
			all_shards.extend(shard_buf.into_batch());
			total_extend_us += t_extend.elapsed().as_micros();

			tracing::trace!("Finished sending frame {frame_number}.");
		}

		tracing::trace!(
			"Packetize breakdown: alloc_us={total_alloc_us} data_write_us={total_data_write_us} fec_encoder_us={total_fec_encoder_us} fec_compute_us={total_fec_compute_us} fec_headers_us={total_fec_headers_us} extend_us={total_extend_us}",
		);

		Ok(all_shards)
	}

	fn get_fec_encoder(&mut self, nr_data_shards: usize, nr_parity_shards: usize) -> Result<&mut ReedSolomon, ()> {
		Ok(match self.fec_encoders.entry((nr_data_shards, nr_parity_shards)) {
			Entry::Occupied(e) => {
				tracing::trace!("Found a FEC encoder for this combination of shards.");
				e.into_mut()
			},
			Entry::Vacant(e) => {
				tracing::trace!("No FEC encoder for this combination of shards, creating a new one.");
				let encoder = e.insert(
					ReedSolomon::new(nr_data_shards, nr_parity_shards)
						.map_err(|e| tracing::warn!("Couldn't create error correction encoder: {e}"))?,
				);
				tracing::trace!("Finished preparing FEC encoder.");

				encoder
			},
		})
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use std::collections::BTreeMap;

	fn packetizer() -> Packetizer {
		let (_, keys) = tokio::sync::watch::channel(crate::session::SessionKeyData {
			remote_input_key: vec![0x42; 16],
			remote_input_key_id: 1,
		});
		Packetizer::new(false, keys)
	}

	/// A frame that exactly fills `data_shards` packets of 80 bytes.
	fn frame(data_shards: usize) -> Vec<u8> {
		(0..data_shards * 64 - VIDEO_FRAME_HEADER_SIZE)
			.map(|index| (index % 251) as u8)
			.collect()
	}

	/// The packets of each block, data first, in block order.
	fn blocks(batch: &ShardBatch) -> Vec<Vec<&[u8]>> {
		let mut blocks = BTreeMap::<u8, Vec<&[u8]>>::new();
		for packet in batch.as_bytes().chunks_exact(batch.shard_size()) {
			blocks.entry((packet[27] >> 4) & 3).or_default().push(packet);
		}
		blocks.into_values().collect()
	}

	/// A block's data count and the parity Moonlight derives from its advertised percentage.
	fn counts(packet: &[u8]) -> (usize, usize) {
		let fec_info = u32::from_le_bytes(packet[28..32].try_into().unwrap()) as usize;
		let (data, percentage) = (fec_info >> 22, (fec_info >> 4) & 0xff);
		(data, (data * percentage).div_ceil(100))
	}

	#[test]
	fn frames_are_split_evenly_across_blocks() {
		for (shards, layout) in [
			(600, vec![(200, 40); 3]),
			(900, vec![(225, 30); 4]),
			(1009, vec![(253, 0), (252, 3), (252, 3), (252, 3)]),
			(4092, vec![(1023, 0); 4]),
		] {
			let data = frame(shards);
			let batch = packetizer()
				.packetize(&data, FrameType::Key, None, 80, 2, 20, 1, &mut 0, 0, 0)
				.unwrap();
			let blocks = blocks(&batch);
			let wire: Vec<_> = blocks.iter().map(|block| counts(block[0])).collect();
			assert_eq!(wire, layout, "{shards} data packets");
			let sent: Vec<u8> = blocks
				.iter()
				.flat_map(|block| &block[..counts(block[0]).0])
				.flat_map(|packet| &packet[PAYLOAD_OFFSET..])
				.copied()
				.collect();
			assert!(sent[VIDEO_FRAME_HEADER_SIZE..] == data[..], "{shards} data packets");
		}
	}

	#[test]
	fn oversized_frame_does_not_consume_sequence_numbers() {
		let mut sequence = 77;
		let result = packetizer().packetize(&frame(4093), FrameType::Key, None, 80, 2, 20, 1, &mut sequence, 0, 0);
		assert!(result.is_err());
		assert_eq!(sequence, 77);
	}

	#[test]
	fn parity_matches_the_advertised_percentage() {
		for (data_shards, percentage, minimum) in
			[(213, 20, 0), (1, 20, 2), (40, 0, 2), (40, 20, u32::MAX), (600, 100, 2)]
		{
			let batch = packetizer()
				.packetize(
					&frame(data_shards),
					FrameType::Key,
					None,
					80,
					minimum,
					percentage,
					1,
					&mut 0,
					0,
					0,
				)
				.unwrap();
			for block in blocks(&batch) {
				let (data, parity) = counts(block[0]);
				assert_eq!(
					block.len(),
					data + parity,
					"{data_shards} data packets, minimum {minimum}"
				);
				assert!(parity > 0, "{data_shards} data packets, minimum {minimum}");
			}
		}
	}

	#[test]
	fn pyrowave_packets_carry_the_critical_count_and_record_flags() {
		const PACKET_SIZE: usize = 1392;
		let payload_size = PACKET_SIZE - NV_VIDEO_PACKET_SIZE;
		// Three payloads of frame data: the first two are critical, the third
		// starts in the middle of a record.
		let data = vec![0xAB; payload_size * 3 - VIDEO_FRAME_HEADER_SIZE - 100];
		let records = RecordLayout {
			record_starts: vec![true, true, false],
			critical_packets: 2,
		};
		let mut sequence_number = 0;
		let batch = packetizer()
			.packetize(
				&data,
				FrameType::Key,
				Some(&records),
				PACKET_SIZE,
				2,
				20,
				7,
				&mut sequence_number,
				0,
				0,
			)
			.unwrap();

		// Two critical packets with two parity packets, then one unprotected packet.
		assert_eq!(batch.shard_count(), 5);
		assert_eq!(sequence_number, 5);
		let packets: Vec<&[u8]> = batch.as_bytes().chunks_exact(batch.shard_size()).collect();
		let extra_flags: Vec<u8> = packets.iter().map(|packet| packet[NV_PACKET_OFFSET + 9]).collect();
		assert_eq!(extra_flags[0], EXTRA_FLAG_PYROWAVE_RECORD_START);
		assert_eq!(extra_flags[1], EXTRA_FLAG_PYROWAVE_RECORD_START);
		assert_eq!(extra_flags[4], 0);
		assert_eq!(counts(packets[0]), (2, 2));
		assert_eq!(counts(packets[4]), (1, 0));
		// Block 0 of two, then block 1 of two.
		assert_eq!(packets[0][NV_PACKET_OFFSET + 11], 1 << 6);
		assert_eq!(packets[4][NV_PACKET_OFFSET + 11], 1 << 4 | 1 << 6);

		let header = &packets[0][PAYLOAD_OFFSET..PAYLOAD_OFFSET + VIDEO_FRAME_HEADER_SIZE];
		assert_eq!(u16::from_le_bytes([header[4], header[5]]) as usize, payload_size - 100);
		assert_eq!(u16::from_le_bytes([header[6], header[7]]), 2);
	}

	#[test]
	fn pyrowave_protects_only_the_critical_packets() {
		let plan = plan_pyrowave_blocks(400, 30, 20, 2).unwrap();
		assert_eq!(
			plan[0],
			BlockPlan {
				start: 0,
				end: 30,
				parity: 6,
				fec_percentage: 20
			}
		);
		assert!(plan[1..].iter().all(|block| block.parity == 0));
		assert_eq!(plan.last().unwrap().end, 400);

		// Nothing is critical, or FEC is off: no parity at all.
		for plan in [plan_pyrowave_blocks(300, 0, 20, 2), plan_pyrowave_blocks(300, 4, 0, 7)] {
			let plan = plan.unwrap();
			assert!(plan.iter().all(|block| block.parity == 0));
			assert_eq!(plan.last().unwrap().end, 300);
		}
	}

	#[test]
	fn pyrowave_blocks_grow_to_the_wire_limit() {
		let plan = plan_pyrowave_blocks(2900, 100, 20, 2).unwrap();
		assert_eq!(plan.len(), MAX_FEC_BLOCKS);
		assert!(plan[1..].iter().all(|block| block.end - block.start > MAX_SHARDS));
		assert_eq!(plan.last().unwrap().end, 2900);

		// Three blocks of 1023 packets follow the critical one, and no more.
		let limit = 100 + 3 * MAX_DATA_SHARDS_PER_BLOCK;
		assert_eq!(
			plan_pyrowave_blocks(limit, 100, 20, 2).unwrap().last().unwrap().end,
			limit
		);
		assert_eq!(plan_pyrowave_blocks(limit + 1, 100, 20, 2), None);

		// A frame filling the advertised capacity fits, with or without the critical block.
		for critical_fec in [false, true] {
			let capacity = Packetizer::pyrowave_frame_capacity(80, critical_fec);
			let packets = (VIDEO_FRAME_HEADER_SIZE + capacity).div_ceil(64);
			assert!(plan_pyrowave_blocks(packets, 200, if critical_fec { 20 } else { 0 }, 2).is_some());
		}
	}
}
