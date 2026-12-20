-- Distill (Open Images) catalog + orders used by the trained Child 1/Child 2 models.
-- Generated from data/catalog/distill_catalog.json; runs after 01_init.sql (alphabetical order).
INSERT INTO catalog (catalog_id, name, category, description, unit_weight_g) VALUES
  ('IND-AUT', 'Automotive & Mechanical Assemblies', 'mechanical_component', 'Vehicle subassemblies, engine hardware, wipers, calipers, and brackets', 1250.0),
  ('IND-WHL', 'Industrial & Vehicle Wheel Rim', 'mechanical_component', 'Cast alloy or steel wheel rim assembly', 4500.0),
  ('IND-TIR', 'Rubber Pneumatic Tire', 'mechanical_component', 'Heavy tread rubber tire assembly', 6200.0),
  ('PPE-HLM', 'Protective Safety Helmet', 'safety_gear', 'Impact-rated protective helmet for warehouse & workshop zones', 420.0),
  ('PPE-BOT', 'Reinforced Work Boot', 'safety_footwear', 'Protective work footwear with treaded sole', 980.0),
  ('CONT-BOX', 'Packaging Carton & Storage Box', 'packaging', 'Corrugated carton or rigid storage case for parts intake', 310.0),
  ('CONT-BTL', 'Industrial Fluid / Sample Bottle', 'container', 'Sealed glass or polymer container bottle', 260.0),
  ('STAT-PEN', 'Bench Marking Pen', 'bench_marking', 'Ballpoint or technical bench marking instrument', 22.0),
  ('EQP-LMP', 'Inspection Work Lamp', 'lighting_inspection', 'Benchtop or ceiling inspection luminaire', 780.0),
  ('ELEC-KEY', 'Workstation Computer Keyboard', 'bench_peripheral', 'Mechanical or membrane workstation keyboard', 820.0),
  ('ELEC-PHN', 'Handheld Mobile Device', 'handheld_device', 'Shop-floor mobile scanner or phone', 195.0),
  ('ELEC-HDP', 'Noise-Attenuating Headset', 'audio_ppe', 'Over-ear acoustic comms headset', 310.0)
ON CONFLICT (catalog_id) DO NOTHING;

INSERT INTO orders (order_id, catalog_id, expected_qty, received_qty, status, notes) VALUES
  ('PO-DISTILL-AUT-1', 'IND-AUT', 2, 0, 'open', 'Mechanical intake check'),
  ('PO-DISTILL-WHL-1', 'IND-WHL', 1, 0, 'open', 'Single wheel assembly replenishment'),
  ('PO-DISTILL-TIR-1', 'IND-TIR', 4, 1, 'open', 'Partial tire bay delivery'),
  ('PO-DISTILL-HLM-1', 'PPE-HLM', 1, 0, 'open', 'PPE helmet cage intake'),
  ('PO-DISTILL-BOT-1', 'PPE-BOT', 2, 0, 'open', 'PPE footwear rack refill'),
  ('PO-DISTILL-BOX-1', 'CONT-BOX', 3, 0, 'open', 'Packaging replenishment'),
  ('PO-DISTILL-BTL-1', 'CONT-BTL', 2, 0, 'hold', 'Quality hold pending chemical seal verification'),
  ('PO-DISTILL-PEN-1', 'STAT-PEN', 5, 0, 'open', 'Bench stationary stock'),
  ('PO-DISTILL-LMP-1', 'EQP-LMP', 1, 0, 'open', 'Inspection bench lamp check'),
  ('PO-DISTILL-KEY-1', 'ELEC-KEY', 1, 0, 'open', 'Workstation terminal keyboard'),
  ('PO-DISTILL-PHN-1', 'ELEC-PHN', 2, 0, 'open', 'Handheld barcode terminal batch A'),
  ('PO-DISTILL-PHN-2', 'ELEC-PHN', 3, 0, 'open', 'Ambiguous secondary mobile order - requires escalation if single scan')
ON CONFLICT (order_id) DO NOTHING;
