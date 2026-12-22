import test from 'node:test';
import assert from 'node:assert/strict';
import { crc32, createZipArchive } from './zipBuilder';

test('crc32 matches standard IEEE 802.3 test vector for "123456789"', () => {
  assert.equal(crc32(Buffer.from('123456789', 'utf8')), 0xcbf43926);
});

test('createZipArchive writes valid local headers, central directory, and EOCD markers', () => {
  const archive = createZipArchive([
    { path: 'dronelab-desktop/package.json', content: '{"name":"dronelab-desktop"}' },
    { path: 'dronelab-desktop/scripts/build-dmg.sh', content: '#!/usr/bin/env bash\necho ok\n', executable: true },
  ]);

  // Local file header magic PK\x03\x04
  assert.equal(archive.readUInt32LE(0), 0x04034b50);
  // End of central directory magic PK\x05\x06 at last 22 bytes
  assert.equal(archive.readUInt32LE(archive.length - 22), 0x06054b50);
  // Total entry count = 2
  assert.equal(archive.readUInt16LE(archive.length - 12), 2);
  // File contents present cleanly
  assert.ok(archive.includes(Buffer.from('dronelab-desktop/scripts/build-dmg.sh', 'utf8')));
});
